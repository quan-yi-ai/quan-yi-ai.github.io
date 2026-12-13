---
title: "PyTorch 编译器：torch.compile 做了什么"
description: "用矩阵乘、ReLU 和行归约追踪 torch.compile：FX Graph、Guard、AOTAutograd、Inductor 融合和 CUDA Graph。"
tags: [operators, training]
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
---

# PyTorch 编译器：torch.compile 做了什么

`torch.compile` 不会把所有 Python 都变成 GPU 指令。它先把可分析的 Tensor 计算抓成图，再决定哪些中间张量可以不落到设备内存、哪些 Kernel 可以不用单独启动。用同一段计算追三个结果：Dynamo 抓到了哪几个节点，训练的反向还要用哪些值，以及 Inductor 可以省掉哪些中间张量。

```python
import torch

def f(x, w):
    z = x @ w + 1
    return torch.relu(z).sum(dim=1)
```

## 一、Dynamo 抓到了什么？

**Dynamo 记录算子和数据依赖，不必真的把矩阵乘算完才知道输出的形状。** 它跟踪当前 Python Frame 的字节码，使用 Fake Tensor 推导诸如形状、dtype 和设备这些信息。这里的 `x[M,K]` 和 `w[K,N]` 产生 `[M,N]`，直到 `sum(dim=1)` 才变成 `[M]`。给 `torch.compile` 一个打印 FX Graph 的后端，就能看到 Dynamo 实际交出了什么。

```python
def show_graph(gm, example_inputs):
    print(gm.code)
    return gm.forward

x = torch.tensor([[1., -2.], [-2., 3.]])
w = torch.tensor([[2., -1.], [1., 3.]])
print(torch.compile(f, backend=show_graph, fullgraph=True)(x, w))
```

PyTorch 2.10.0 CPU 实际抓到四个计算节点，去掉变量别名和清理引用后是：

```python
matmul = x @ w
z = matmul + 1
relu = torch.relu(z)
rows = relu.sum(dim=1)
return (rows,)
```

整段最后打印 `tensor([ 1., 12.])`。

这个打印后端走的是 `gm.forward`，不是 Inductor，不能拿它的用时当作编译加速。**FX 图里仍有四个计算节点，不等于设备上要发四个 Kernel。**

如果在 `z` 后插入 `if z.mean().item() > 0: print("positive")`，分支需要 Tensor 的真实值，`print` 也有 Python 副作用。默认设置下可能发生 **Graph Break**：先执行可捕获区域，回到 Python 处理这段，再尝试继续抓图。要定位断点，可以先试 `fullgraph=True`；不能抓成一张图时会报错。它要求的一张图仍是 **FX Graph**，并不是一条 GPU Kernel。

## 二、Guard 决定已有版本能不能复用

上面的 FX 图是某些假设下抓出来的。**Guard 检查这些假设是否仍成立**，不检查“这组输入值上次有没有算过”。比如 `w` 固定为 `[128,64]`，如果只把 `x[32,128]` 的元素换掉，相关条件不变，它可以用同一份编译结果重新计算。换成 `x[64,128]`，固定第一维为 32 的版本就不适用；动态版本如果覆盖 64，还可能复用。其他 Guard 也可以检查 dtype、设备、Stride 或关联的 Python 状态，不只有 Shape。

用 `TORCH_LOGS=recompiles,graph_breaks` 区分两类问题：**断图是这段执行没抓成一张图；重编译是已有可用版本都没通过 Guard 后，又为这次执行编译新版本**。这两种事件不应混着数。尺寸变化后，默认策略可能编译一个能接受更多尺寸的版本；后续新尺寸也可能命中它。达到限制后还可能退回 eager，而不是不断编译。

## 三、AOTAutograd 在前向和反向之间留下什么？

把 `f(x, w).sum()` 当作 Loss。反向会用到 `z > 0` 的信息，因为 ReLU 在不通过的位置输出梯度 0。对一般的逐行上游梯度，先把每行那个值广播回该行，再用掩码得到 `dZ`。需要输入梯度时算 `dX = dZ @ Wᵀ`；需要权重梯度时算 `dW = Xᵀ @ dZ`。这里 `z` 不是模型最终输出，却可能影响反向，这就是为什么只看前向输出还不够。

仍用第一节的两个矩阵：加 1 后的 `z` 是 `[[1,-6],[0,12]]`，PyTorch 的 ReLU 在零处也取梯度 0；因此对行和再求和，`dZ` 就是 `[[1,0],[0,1]]`。若两份输入都要求梯度，`dX = [[2,1],[-1,3]]`，`dW = [[1,-2],[-2,3]]`。这是手算的梯度依赖，不代表编译器必须保存整个 `z`。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 780px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：矩阵乘、加法、ReLU 与逐行求和的前向及反向图"><img width="2800" height="1264" src="../public/images/figures/pytorch-compiler-illustrated-01.jpg" alt="矩阵乘、加法、ReLU 与逐行求和的前向及反向图" loading="lazy" /></button></div>
  <figcaption>图里的 y 对应正文的 W。黄色虚线标出这段反向需要的输入和 ReLU 掩码。<a href="https://www.bilibili.com/video/BV149h16QE7p">《图解 PyTorch 编译器》原图</a></figcaption>
</figure>
</div>

AOTAutograd 在编译路径上追踪前向与反向的联合图，再由分区器切开。哪些值留到反向、哪些算子重算，要看分区策略和代价；不能把整个过程等同于“训练总是两张整图一次编译完”。如果前向抓成了多个区域，就要按各区域看。也不要把这里的 AOTAutograd 和打包部署用的 AOTInductor 当成同一件事。

## 四、先把别名写清，再谈优化

看一个最小反例：`x=[2,4,6]`，`v=x[:2]`，执行 `v.add_(1)` 后，后续读 `x` 应得到 `[3,5,6]`，因为 `v` 和 `x` 共用存储。单把 `add_` 换成 `v = v + 1` 会把修改留在新值里，后面读到旧 `x`，语义就错了。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 440px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：对 view 原地写入前后，读取原 tensor 必须看到更新"><img width="440" height="294" src="../public/diagrams/pytorch-compiler-night/compiler-functionalization-alias.svg" alt="对 view 原地写入前后，读取原 tensor 必须看到更新" loading="lazy" /></button></div>
  <figcaption>函数化把内部的原地更新表达为新值和依赖；输入可观察的修改仍要保留。</figcaption>
</figure>
</div>

**Functionalization** 处理的是更新与别名，后续读应接到更新后的值；若调用者能观察到输入被修改，函数返回前还可能需要写回。**Decomposition** 则处理算子表达，例如稳定 Softmax 可以表达为减最大值、指数、求和再归一化。分解暴露图内的运算，不意味着每个子运算都要各发一个 Kernel，也不意味着所有调用都会走这套分解。

## 五、Inductor 为什么能少物化两个 Tensor？

假设先让外部 GEMM 产出 `P = X @ W`，并把 `P` 保留为一块设备缓冲区。没有融合时，后面可能分别写出 `Z = P + 1` 和 `R = ReLU(Z)`，求和 Kernel 再读 `R`。如果调度和归约布局允许，Inductor 可以把这三步组合起来：**读入 P 的元素时就做加法和 ReLU，直接参与行归约，只写行结果**。此时 `Z` 和 `R` 不需要各占一个全局缓冲区。

套回第一节，第一行的 0、−7 可以读进来后直接累加 `max(0+1,0) + max(-7+1,0) = 1`；第二行同样得到 12。这里只算前向输出；训练时还要满足第三节的梯度依赖。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 440px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：保留 GEMM 边界时，三步分别执行和归约融合的缓冲区对照"><img width="440" height="335" src="../public/diagrams/pytorch-compiler-night/compiler-fusion-boundaries.svg" alt="保留 GEMM 边界时，三步分别执行和归约融合的缓冲区对照" loading="lazy" /></button></div>
  <figcaption>这里比较的是一种可行的调度：GEMM 的 P 仍然物化，省掉的是 Z 和 R 两个中间缓冲区，不是把所有显存流量都省掉。</figcaption>
</figure>
</div>

FX 节点告诉 Inductor **算什么**；降级后的 IR 还要表达索引和读写，例如 `rows[i] = sum(max(P[i,j] + 1, 0) for j in row)`。调度器依此判断哪些工作可以合并，同时考虑归约范围、布局、其他消费者与资源开销。图里省的是两份中间张量的全局访存；真正走到 HBM 的字节数还取决于缓存。GEMM 也可能采用支持 Epilogue 的模板或厂商库，最终 Kernel 划分以实际生成代码和 profiler 为准。

Triton 代码描述每个程序实例负责的一块索引。下面只用伪代码表示后半段如何融合，**不是实测生成的 Triton，也不假定一行必由一个程序实例处理**：

```text
读 P 中这组行和列的 tile
对有效列做 max(P + 1, 0)
沿列累加；长行可先求分块部分和，再合并
写行结果
```

想知道自己的模型用了哪条路径，用 `TORCH_LOGS=output_code` 看 Inductor 输出的代码，再用 profiler 核对实际的 Kernel 启动与耗时。若要量 HBM 流量，用 GPU 的 DRAM 硬件计数器；张量分配记录不能替代字节流量。融合变大也可能增加寄存器压力，因此 Kernel 数少不是性能结论。

## 六、编译成本、Autotune 和 CUDA Graph 不是一回事

冷启动的首次调用除了执行计算，还要付出抓图和编译成本；同一个进程中，Guard 命中后能复用已编译路径；跨进程则还要看持久缓存的键、版本和设备配置。`max-autotune` 可能在适用路径上实测多个 GEMM 候选，以更高的一次性成本换稳态速度。短命进程或频繁重编译时，这笔账未必合算。

CUDA Graph 不负责决定加法和 ReLU 能不能融合。它捕获**已经选好的 CUDA 工作序列**，在满足地址、形状和依赖要求时重放，从而减少 CPU 端重复发射。动态推理常用分桶，让相近形状走可复用的路径；不是任意形状都能共用一份 CUDA Graph。比较收益时分别记录**冷启动时间、重编译次数、稳态延迟、峰值显存**，别用一次端到端快慢替代归因。若结果异常，可依次用 `eager`、`aot_eager`、`inductor` 后端缩小范围。

## 七、模式重写：为什么先改哪一处会影响结果？

前面的融合例子解释「相邻计算如何合并执行」。这里换一个问题：如果要先改写计算图，**即使两个改写都正确，一次扫描也未必能用完所有规则**。`PatternMatcherPass.apply` 先收集候选，再按逆序检查；本轮新建节点不会自动加入这份已收集的候选表。用 `a-b → a+(-b)`，并让 `b=-x`：第一遍新建双重取负，第二遍应用 `-(-x) → x`，第三遍无改动，命中是 **1／1／0**。这是特定 pass 的演示结果，不代表 Inductor 整条流水线只做一次扫描。

<details>
<summary>延伸：MLIR 的遍历顺序、工作列表和等式饱和</summary>

### 同样的规则，为什么会走到两个结果？

```mlir
%c2 = arith.constant 2 : i32
%m = arith.muli %x, %c2 overflow<nsw> : i32
%q = arith.divsi %m, %c2 : i32
return %q : i32
```

`nsw` 是 **No Signed Wrap**：带这个标记的乘法如果发生有符号溢出，会产生 poison。对有定义的输入，乘 2 再除 2 才能还原 `x`；不能把这条化简直接套到允许环绕的乘法上。

- **先看除法。** `divsi` 的 fold 认出上游是带 `nsw` 的乘法，而且乘数与除数都是 2，直接把结果替换为 `%x`。没有使用者的乘法和常量随后删除。
- **先看乘法。** 示例额外注册的规则把乘 2 换成左移一位；要保留上述溢出语义，可在 `shli` 上也保留 `nsw`。轮到除法时，上游是移位，原来的 fold 不匹配，因此停在 `shli → divsi`。

<figure align="center">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：同一段整数 IR 先处理除法与先处理乘法的两种结果"><img width="740" height="319" src="../public/diagrams/rewrite-order.svg" alt="同一段整数 IR 先处理除法与先处理乘法的两种结果" loading="lazy" /></button>
  <figcaption>同一输入、同一规则集。分叉发生在 divsi 检查上游时：一边仍是 muli，另一边已经变成 shli。</figcaption>
</figure>

这个差异来自 **MLIR 20.1.8 的折叠实现与额外加入的演示规则**，不是说 MLIR 自带规范化或 PyTorch 一定会产生右边的结果。[MLIR 20.1.8 的 ArithOps.cpp](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Dialect/Arith/IR/ArithOps.cpp)

### 为什么改过的节点还会被再看一次？

一条规则分 **匹配**和**替换**：匹配看当前节点及其上下游是否符合条件；替换建立新节点，把旧值的使用者接到新值上。MLIR 的 `matchAndRewrite` 要求匹配失败时不改 IR，成功时通过 `PatternRewriter` 修改。驱动器借它收到新建、修改和删除通知。多个模式都能试时，`PatternBenefit` 是规则的优先级，不是运行整个图比较谁更快。规则还可用 DRR（基于 TableGen）、PDL，或可编译为 PDL 的 PDLL 来表达。[MLIR Pattern Rewriting](https://mlir.llvm.org/docs/PatternRewriter/)

用 `A=x+0`、`B=2×3`、`C=A+B`、`D=C+3` 看工作列表（worklist）。驱动器处理一个 op 时，会尝试清理死代码、做 fold，再尝试模式。在这个例子中，`C` 第一次被检查时，`B` 还不是常量，合并两次常量加法的规则没命中；`B` 折叠为 6 后，`C` 的操作数变了，它就被放回工作列表。第二次检查把 `C` 化成 `x+6`，随后 `D` 化成 `x+9`。

<figure align="center">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：B 折叠为常量 6 后将使用者 C 放回工作列表，改写传播到 D"><img width="740" height="256" src="../public/diagrams/rewrite-worklist.svg" alt="B 折叠为常量 6 后将使用者 C 放回工作列表，改写传播到 D" loading="lazy" /></button>
  <figcaption>决定要不要再看 C 的，不是它排在第几行，而是它用到的值有没有被替换。</figcaption>
</figure>

在这组演示日志中，第一轮处理 17 次把图化成「常量 9、加法、返回」三个 op，第二轮处理 3 次没有改动，合计 20 次。**不动点**是再应用这套规则也没有变化，不等于找到成本最低的 IR。像“某节点依赖其上游的上游”这样的匹配，也未必只靠直接使用者的通知覆盖，所以区域驱动器可以重建 worklist 再检查一轮。若同时允许 `muli → shli` 和 `shli → muli`，同一轮内就可能一直来回改；限制迭代轮数和限制单轮改写次数是两道不同的保险。[MLIR 工作列表驱动器](https://github.com/llvm/llvm-project/blob/llvmorg-20.1.8/mlir/lib/Transforms/Utils/GreedyPatternRewriteDriver.cpp)

### 保留旧写法，能绕开顺序问题吗？

开头那两条路径各自都停了，却不能再改到同一结果，说明这套规则不是**汇合的（confluent）**。汇合是指从同一表达式走出的不同改写路径仍能在后面会合；若规则既会终止又汇合，最终规范形才与改写顺序无关。盲目补回一条反向规则则可能引入循环。

一种做法是保留**一批候选图**。TASO 自动枚举和验证图替换规则，用代价模型搜索，把略差于当前最优、但仍在阈值内的候选留在队列，因而可以先走一步看似更贵的改写。另一种是用 **e-graph** 把等价写法放进同一个等价类（e-class），父节点引用等价类而不是某个固定写法。以开头的整数语义为例，原乘法还在时，除法的化简不会因先过一遍移位规则而失去匹配对象；最后由抽取器按代价选一个结果。这里保留 `nsw` 等语义条件，不把整数移位当成实数运算。

<figure align="center">
  <button class="asb-zoom-trigger" type="button" aria-label="放大：e-graph 保留 muli 与 shli 两种等价写法，然后把 divsi 的结果与 x 合并"><img width="740" height="346" src="../public/diagrams/rewrite-egraph.svg" alt="e-graph 保留 muli 与 shli 两种等价写法，然后把 divsi 的结果与 x 合并" loading="lazy" /></button>
  <figcaption>e-graph 添加等价写法而不删原写法；除法仍能匹配原乘法，再把结果的等价类与 x 合并。</figcaption>
</figure>

**等式饱和（Equality Saturation）**不断加入可证明等价的表达式，直到没有新增，或达到资源上限，再抽取结果。`egg` 是这类优化的库；TENSAT 把它用在张量图上。融合与拆分一类规则会快速扩大搜索空间，抽取也得考虑共享子图只应计一次成本。TENSAT 为此比较了贪心抽取与整数线性规划（ILP）。论文报告相对 TASO，优化后图在其基准中**最多快 16%**，优化过程**平均用时约为 TASO 的 1/48**；这不是 PyTorch 或 MLIR 的加速数字。[TASO](https://doi.org/10.1145/3341301.3359630)

碰到一条规则没生效，先看**它要找的结构是不是已被前一条改掉**，再看**新节点有没有机会在本轮或下轮被重新访问**。这两个问题比单看有没有写这条规则更有用。

</details>

## 参考资料

- [PyTorch 编译模型与 Graph Break](https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html) · [Functionalization](https://docs.pytorch.org/docs/stable/generated/torch.func.functionalize.html)
- [PyTorch Kernel Fusion](https://pytorch.org/blog/why-is-pytorch-compile-so-fast-kernel-fusion/) · [Inductor PatternMatcher 源码](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/_inductor/pattern_matcher.py#L1971-L2052) · [CUDA Graph Trees](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/torch.compiler_cudagraph_trees.html)
- [egg](https://arxiv.org/abs/2004.03082) · [TENSAT](https://arxiv.org/abs/2101.01332)
- [视频合集](https://space.bilibili.com/106695488/channel/collectiondetail?sid=9198587)（机制参考；图中沿用本文独立算例和口径）。
