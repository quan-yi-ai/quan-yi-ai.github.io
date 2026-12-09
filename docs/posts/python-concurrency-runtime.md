---
title: Python 并发模型：从 asyncio、GIL 到多进程
description: 从 CPython 的执行模型出发，深入理解 Event Loop、Coroutine、Task、Future、TaskGroup、GIL、线程池和多进程的正确边界。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: []
---

<div class="asb-story-header python-runtime-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="python并发模型" tabindex="-1">Python 并发模型：从 asyncio、GIL 到多进程</h1>
  <p class="asb-story-subtitle"><strong>协程、线程和进程，究竟分别在解决什么瓶颈？</strong></p>
</div>

设一个服务同时处理一百个请求。大部分请求若在等网络，事件循环可以趁等待推进其他请求；如果请求主要在执行纯 Python 计算，瓶颈就变成了 CPU。选协程、线程还是进程时，先判断任务在哪里等待、在哪里执行，以及是否共享状态。

这篇以通常启用 GIL 的 CPython 为背景。Python 3.13 起也有可选的 free-threaded 构建，后面会单独说明哪些线程结论不能照搬。

## 一、并发与并行首先是两种不同的概念

<strong>并发（Concurrency）</strong> 关注多个任务在一段时间内交替推进；<strong>并行（Parallelism）</strong> 关注多个计算在同一时刻真正运行。一个事件循环可以在单线程中并发处理多个网络请求，但并不会因此让一段纯 Python CPU 密集型循环占用多个 CPU Core。

<table align="center">
<thead>
<tr>
<th>场景</th>
<th>核心开销</th>
<th>常见策略</th>
</tr>
</thead>
<tbody>
<tr>
<td>同时等待多个 HTTP / Socket 请求</td>
<td>I/O 等待</td>
<td><code>asyncio</code>、异步网络库</td>
</tr>
<tr>
<td>调用可能释放 GIL 的 C 扩展或执行阻塞 I/O</td>
<td>执行与 I/O 调度</td>
<td>Thread / ThreadPool</td>
</tr>
<tr>
<td>大量纯 Python CPU 运算（传统带 GIL 构建）</td>
<td>CPU 执行</td>
<td>多进程、原生代码、可并行后端</td>
</tr>
<tr>
<td>长期维护模型与业务状态的服务</td>
<td>状态与生命周期</td>
<td>进程、线程、Actor 或服务组件</td>
</tr>
</tbody>
</table>

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 510px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：示意：协程、线程与进程所处的执行层"><img width="420" height="217" src="../public/diagrams/python-runtime-execution-lanes.svg" alt="示意：协程、线程与进程所处的执行层" loading="lazy" /></button></div>
  <figcaption><div align="center">这三行比较的是调度和隔离的边界，不是三种工具的速度排名。</div></figcaption>
</figure>
</div>

## 二、asyncio：单线程如何处理多个等待中的任务？

### Coroutine 不是立即执行的函数结果

这里的 `async def` 不含 `yield`，定义的是协程函数。调用它会得到一个 Coroutine Object，只有被 `await`、包装成 Task 或以其他方式驱动时才会执行。

```python
import asyncio

async def fetch(name, delay):
    print(f"start {name}")
    await asyncio.sleep(delay)
    print(f"done {name}")
    return name

async def main():
    result = await fetch("A", 1)
    print(result)

asyncio.run(main())
```

`asyncio.run()` 通常作为顶层异步程序入口：创建并管理事件循环，执行主协程，最后清理相关资源。一个已经运行事件循环的线程中，不应再直接嵌套调用 `asyncio.run()`。

### await 的关键作用：让出控制权

`await` 等待尚未就绪的 I/O 或其他可等待对象时，当前协程可以挂起。事件循环随即调度其他就绪任务；原任务收到完成通知后再继续。如果结果已经就绪，`await` 可以直接返回，当前任务未必会让出执行权。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 510px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：示意：A 等 I/O 时 B 获得同一个线程的执行权"><img width="420" height="173" src="../public/diagrams/python-await-single-thread.svg" alt="示意：A 等 I/O 时 B 获得同一个线程的执行权" loading="lazy" /></button></div>
  <figcaption><div align="center">读上方时间线：B 只是趁 A 等待时运行，两个任务没有同时占用同一个线程。</div></figcaption>
</figure>
</div>

一个重要的细节是：**`async def` 里的代码并不会自动非阻塞**。如果在异步函数里调用 `time.sleep(2)` 或执行耗时的同步计算，就会堵住运行它的事件循环线程。应将其替换为异步 I/O，或适当移交线程池/进程池。

```python
async def good():
    await asyncio.sleep(1)  # 允许事件循环运行其他任务

async def bad():
    import time
    time.sleep(1)           # 阻塞当前线程的事件循环
```

## 三、Task、Future 和并发结果的组织

Coroutine 是尚待驱动的协程；`asyncio.Task` 把协程安排到事件循环中推进，并提供 Future 风格的接口来等待结果。普通 `asyncio.Future` 则是结果占位符，可以由回调在 I/O 完成后填入结果或异常；它不负责执行一个协程。下面的示例沿用上一节的 `fetch` 和 `import asyncio`。

```python
async def main():
    a = asyncio.create_task(fetch("A", 2))
    b = asyncio.create_task(fetch("B", 1))
    values = await asyncio.gather(a, b)
    print(values)  # 按传入顺序返回 ["A", "B"]

asyncio.run(main())
```

两个请求可以重叠等待，但 `gather` 的结果顺序仍与入参一致，并不取决于任务完成先后。

### gather、wait_for 与取消语义

继续用前面的并发 HTTP 请求。两条都成功时，只需要把结果收齐；如果 A 超时而 B 还在下载，就要先决定 B 是继续拿结果、还是和 A 一起收尾。下面这些 API 的主要差别，就在于等待与取消分别作用到哪一层。

- **`asyncio.gather()`**：并发等待多个可等待对象，并组织它们的结果。默认的 `return_exceptions=False` 会将首个异常传给等待者，但不会因此自动取消其他子任务；取消 `gather` 本身则会向尚未完成的子任务传播取消。
- **`asyncio.wait_for(awaitable, timeout)`**：达到超时时间通常会请求取消目标任务并抛出 `TimeoutError`；实际结束可能还涉及任务的取消清理时间。
- **`asyncio.sleep()`**：暂停当前 Task，让事件循环有机会推进其他任务，并不阻塞线程。
- **`asyncio.wait()`**：按就绪与未就绪集合组织任务，可以用来实现分批处理；与 `gather()` 的结果组织方式不同。

这也是为什么异步系统不能只讨论“快不快”，还要讨论<strong>谁持有 Task、谁负责取消、异常由谁处理</strong>。

### TaskGroup：结构化并发的生命周期边界

如果 A、B 是同一次操作不可分割的两部分，主任务退出时就不该把另一个子任务留在后台。Python 3.11 引入的 `asyncio.TaskGroup` 让相关子任务属于同一个代码范围。一个子任务出现非取消类异常时，其他尚在运行的子任务通常会被取消；退出 `async with` 时等待任务收尾，并将相关异常组织成 `ExceptionGroup` 等形式。进入和退出的协议见[《Python 函数对象与资源协议》](./python-functions-context.md)。

```python
async def main():
    async with asyncio.TaskGroup() as tg:
        t1 = tg.create_task(fetch("A", 1))
        t2 = tg.create_task(fetch("B", 2))
    print(t1.result(), t2.result())

asyncio.run(main())
```

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 510px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：示意：Task B 抛出异常，TaskGroup 取消并等待 Task C"><img width="420" height="190" src="../public/diagrams/python-taskgroup-lifetime.svg" alt="示意：Task B 抛出异常，TaskGroup 取消并等待 Task C" loading="lazy" /></button></div>
  <figcaption><div align="center">B 抛出普通异常时，已结束的 A 不受影响；仍在运行的 C 需要取消并收尾。</div></figcaption>
</figure>
</div>

## 四、GIL 限制了什么，又没有限制什么？

CPython 会先把 Python 源码编译成字节码，再由解释器执行。理解这个分工有助于判断为什么 GIL 会限制纯 Python 计算，而阻塞 I/O 或释放 GIL 的原生扩展可以有不同的执行行为。完整执行过程见文末附录。

在传统带 GIL 的 CPython 构建中，全局解释器锁（Global Interpreter Lock）约束同一解释器内多个线程并行执行 Python 字节码的能力。因此，单纯创建更多线程，通常无法让<strong>纯 Python CPU 密集型循环</strong>利用更多 CPU Core 获得线性加速。

但 GIL 并不是“线程完全没有用”的意思。线程等待 Socket、磁盘 I/O 时可以让其他线程运行；某些原生扩展进行计算时也会释放 GIL，使多个线程有机会真正并行。PyTorch、NumPy 的部分操作还可能使用自身的原生线程池或设备端并行执行。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 510px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：示意：传统 CPython 中单解释器内线程轮换，两个进程可占不同 CPU"><img width="420" height="211" src="../public/diagrams/python-gil-execution-lanes.svg" alt="示意：传统 CPython 中单解释器内线程轮换，两个进程可占不同 CPU" loading="lazy" /></button></div>
  <figcaption><div align="center">横着读是时间；第二组上下两条可在不同 CPU 上同时执行。只比较带 GIL 构建中的纯 Python 字节码。</div></figcaption>
</figure>
</div>

<strong>版本边界：</strong> Python 3.13 起已有可选的 free-threaded CPython 构建，它与传统带 GIL 的构建在并行能力与兼容性方面不同。因此，“所有 Python 线程都不可能并行运行 Python 代码”不再是无需限定的普遍结论。

### GIL 也不是对象与数据竞争的万能保护

在多线程程序中，即使使用传统带 GIL 的 CPython，也不应靠 GIL 替代应用级锁。跨越多个字节码或原生库调用的“读取→修改→写回”操作未必具有业务意义上的原子性；涉及共享资源时，仍需要合理的同步策略。

## 五、线程池、进程池与事件循环的协作

### 把阻塞 I/O 移交线程池

如果要从 `asyncio` 调用一个没有异步 API 的同步 I/O 函数，可考虑 `asyncio.to_thread()`：

```python
import asyncio
import time

def blocking_io():
    time.sleep(1)
    return "ok"

async def main():
    result = await asyncio.to_thread(blocking_io)
    print(result)

asyncio.run(main())
```

这让阻塞操作在其他线程上进行，避免直接堵塞事件循环；但 `to_thread` 并不自动解除传统 GIL 对纯 Python CPU 计算的限制。取消等待它的 Task 也不会强行停止已经在线程里运行的函数；有外部 I/O 或副作用时，仍要依赖底层超时或协作式停止。

### 多进程为什么能实现 CPU 并行？

`multiprocessing` 创建的不同进程通常各自拥有独立的 Python 解释器和虚拟地址空间。它们不共享同一把传统 GIL，因此适合将可分解的 CPU 工作分配给多个 Core。

```python
from concurrent.futures import ProcessPoolExecutor

def square(x):
    return x * x

def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(square, range(8)))
    print(results)

if __name__ == "__main__":
    main()
```

但多进程会引入进程启动、数据序列化、IPC、对象复制与内存占用等成本；小任务可能因为这些开销反而更慢。不同操作系统和 Python 版本的默认进程启动方式也有区别，因此示例采用 `if __name__ == "__main__":` 保护入口。

<table align="center">
<thead>
<tr>
<th>维度</th>
<th>线程池</th>
<th>进程池</th>
</tr>
</thead>
<tbody>
<tr>
<td>地址空间</td>
<td>同一进程内共享</td>
<td>默认相互隔离</td>
</tr>
<tr>
<td>数据传递</td>
<td>可共享对象，需同步</td>
<td>通常经 IPC、序列化或显式共享内存</td>
</tr>
<tr>
<td>传统 CPython 纯 Python CPU 任务</td>
<td>易受 GIL 限制</td>
<td>可以在多核并行执行</td>
</tr>
<tr>
<td>启动与管理开销</td>
<td>通常较低</td>
<td>通常较高</td>
</tr>
<tr>
<td>适合的工作负载</td>
<td>阻塞 I/O、原生扩展等</td>
<td>可分割的 CPU 密集任务</td>
</tr>
</tbody>
</table>

<div id="七、实践中的选择准则" aria-hidden="true"></div>

## 六、实践中的选择准则

判断 Python 并发方案时，可以按以下顺序做决策：

1. <strong>首先明确瓶颈。</strong> 是 CPU 运算、网络/磁盘等待，还是 GPU / 数据库 / 远端服务的吞吐限制？
2. <strong>识别阻塞的位置。</strong> 异步函数内部是否使用同步 I/O 或长时间执行的 Python CPU 循环？
3. <strong>确定状态共享需求。</strong> Task 在同一个事件循环中共享线程上下文，线程共享进程地址空间，多进程则需要明确 IPC/共享内存边界。
4. <strong>落实取消和异常处理。</strong> 长时间运行的服务应明确超时、资源释放和任务归属，而不是让“后台 Task”无限存活。
5. <strong>最后才进行性能测量。</strong> 比较端到端吞吐和尾延迟，不能只看一个协程或一次进程启动耗时。

回到开头的百请求服务：网络调用可以交给事件循环；只有同步 API 的客户端可移到线程池；纯 Python 计算如果成了瓶颈，再测清序列化和进程间通信的成本，判断是否值得拆到进程池。真实服务可以同时用这几种方法，而不是只选一种。

<div id="六、cpython-为什么能执行我们写的-python-文件" aria-hidden="true"></div>

## 附录：CPython 的执行过程

理解 GIL 和执行过程时，有必要把 CPython 的几个阶段分清：

<strong>源码 → Token / Parser → AST → Code Object / Bytecode → 解释器执行。</strong>

```python
import dis

def add_one(x):
    return x + 1

dis.dis(add_one)
```

`dis` 可以查看字节码；它是理解执行模型的观察工具，而不是承诺不同 Python 版本有固定且完全相同的字节码序列。现代 CPython 包含解释器优化、专门化指令等机制，不能机械地把所有版本描述为“每个 Python 表达式只按一个完全静态的逐条执行路径运行”。

在常见的带 GIL 解释器中，线程执行 Python 代码时受 GIL 约束；执行某些阻塞系统调用或释放 GIL 的扩展逻辑时，情况则不同。这与上文线程池的适用边界互相对应。

## 参考资料与验证范围

- [Python asyncio 官方文档](https://docs.python.org/3/library/asyncio.html)
- [Python asyncio Task 与 TaskGroup](https://docs.python.org/3/library/asyncio-task.html)
- [Python threading 与 GIL](https://docs.python.org/3/library/threading.html)
- [Python multiprocessing](https://docs.python.org/3/library/multiprocessing.html) 与 [Future 的取消边界](https://docs.python.org/3/library/concurrent.futures.html#concurrent.futures.Future.cancel)
- [Python free-threaded CPython](https://docs.python.org/3/howto/free-threading-python.html)
- [Python dis 模块](https://docs.python.org/3/library/dis.html)

文中的程序均为展示 API 行为的最小示例，不包含系统性 Benchmark。具体调度开销、并行收益与异常恢复路径需要使用目标 Python 版本和实际负载测量。


<style>
.VPDoc .vp-doc:has(.python-runtime-header) div[class*="language-"] pre {
  padding: 14px 16px;
}
.VPDoc .vp-doc:has(.python-runtime-header) div[class*="language-"] pre code {
  font-size: 14px;
  line-height: 1.6;
}
</style>
