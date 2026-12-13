---
title: Python 函数对象与资源协议：闭包、装饰器、生成器和 with
description: 从函数是一等对象出发，理解装饰器与闭包的环境绑定、生成器的暂停恢复，以及 with/async with 的资源生命周期。
sidebar: false
aside: right
outline: [2, 2]
pageClass: asb-reading
editLink: false
lastUpdated: false
tags: []
---

<div class="asb-story-header">
  <div class="asb-story-breadcrumb"><a href="./index.md">← 返回文章列表</a></div>
  <h1 id="python-function-protocols" tabindex="-1">Python 函数对象与资源协议：闭包、装饰器、生成器和 with</h1>
  <p class="asb-story-subtitle"><strong>从“函数也是对象”到暂停、恢复和资源收尾</strong></p>
</div>

给 `work` 加个计时装饰器，Python 什么时候开始计时？执行 `def` 时创建原函数，并把装饰器返回的包装函数绑定到 `work`。调用 `work(5)` 才开始计时。两者之间，包装函数还得记住它要调用谁。顺着「何时执行、记住什么、出错谁收尾」这三个问题，就能把装饰器、闭包、生成器和 `with` 区分开。

## 一、函数是一等对象，装饰器才有意义

在 Python 中，函数可以被赋值给变量、传给其他函数，也可以作为返回值。

```python
def greet(name):
    return f"Hello, {name}"

alias = greet
print(alias("Python"))
```

函数装饰器利用了这一点：<strong>在函数定义时接收原函数，把装饰器的返回值绑定到函数名</strong>。返回值通常是一个包装函数；如果仍希望用原来的函数名调用它，返回值就必须可调用。

```python
from functools import wraps
import time

def timer(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            print(f"{fn.__name__}: {time.perf_counter()-start:.4f}s")
    return wrapper

@timer
def work(x):
    return x * x

print(work(5))  # 先打印耗时，再打印 25
```

定义 `work` 时，`@timer` 会把原函数传给 `timer`，再把得到的 `wrapper` 绑定到 `work`。之后每次调用 `work(5)` 都进入包装函数，包装函数再通过闭包调用原函数。`functools.wraps` 保留原函数的名称和文档字符串等元数据。

这里的 `timer` 只给普通同步函数计时。拿它包装协程函数，计到的是创建协程对象的时间，不是异步工作的耗时；要量后者，包装函数也要用 `async def`，并在计时区间里 `await` 原函数。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 620px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：装饰器定义时包装与闭包持有原函数"><img width="620" height="378" src="../public/diagrams/python-decorator-closure.svg" alt="装饰器定义时包装与闭包持有原函数" loading="lazy" /></button></div>
  <figcaption><div align="center">定义时建立 wrapper 并重新绑定函数名；调用时才执行包装逻辑和原函数。</div></figcaption>
</figure>
</div>

### 带参数装饰器为什么多一层？

```python
from functools import wraps

def retry(times=3):
    if times < 1:
        raise ValueError("times must be positive")
    def decorate(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            for attempt in range(times):
                try:
                    return fn(*args, **kwargs)
                except Exception:
                    if attempt == times - 1:
                        raise
        return wrapper
    return decorate

@retry(times=3)
def request():
    ...
```

对应关系是 `request = retry(times=3)(request)`。这里省略了幂等性检查和退避策略，所以只是展示语言机制，不是可以直接用于生产网络请求的重试组件。

## 二、闭包：为什么外部函数返回后变量还能存在？

```python
def make_counter():
    count = 0

    def inc():
        nonlocal count
        count += 1
        return count

    return inc

counter = make_counter()
print(counter())  # 1
print(counter())  # 2
```

`make_counter()` 已经返回，但 `inc` 仍引用了外部作用域的 `count`。闭包就是<strong>函数对象与其词法环境绑定</strong>的机制；并非所有外层局部变量都会永远保留，关键在于被内部函数捕获及其引用生命周期。

`nonlocal` 的作用是在嵌套作用域中修改已存在的外层绑定。如果只是读取自由变量，则不一定需要 `nonlocal`。

闭包可以表达小型状态机，但它并不自动保证线程安全；多个线程同时修改捕获的可变状态仍需考虑同步。

闭包让被捕获的变量在外层函数返回后继续可用。生成器还会保留执行位置，让同一个函数体在下次迭代时接着运行。

## 三、生成器：函数如何暂停并恢复？

普通函数调用会沿执行路径运行直到返回或抛出异常。对于这里的普通 `def`，如果函数体包含 `yield`，它就是一个生成器函数：<strong>调用时创建生成器对象，不执行函数体</strong>。

```python
def numbers():
    for i in range(3):
        print("produce", i)
        yield i

g = numbers()
print(next(g))  # produce 0, 然后得到 0
print(next(g))  # produce 1, 然后得到 1
```

每次 `next(g)` 推进到下一个 `yield`，执行帧中的局部变量与控制位置被保留，以便下次继续。生成器是迭代器，但不是所有迭代器都由生成器函数创建。

当一次 `next()` 或 `send()` 调用把生成器推进到 `return` 时，这次调用就会抛出 `StopIteration`；`return value` 的值保存在异常的 `value` 属性中，也可以由 `yield from` 表达式取得。它不是一次普通的 `yield value`。

### Generator 与 Coroutine 不等价

生成器用 `yield` 把值交给迭代它的调用方；`async def` 定义的原生协程用 `await` 等待另一个可等待对象。在 `asyncio` 中，等待尚未完成时才有机会让事件循环运行别的任务。如果在 `async def` 中写 `yield`，得到的是异步生成器，通过 `async for` 消费，不是把它当作普通协程直接 `await`。

对于数据处理中的流式迭代，生成器常用于避免一次性构造完整列表；但是否节约内存取决于上游输入、缓存和下游是否立即消费。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure asb-figure--cover" style="--asb-figure-width: 710px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大 Python 函数与资源协议图"><img width="710" height="407" src="../public/diagrams/python-runtime-protocols.svg" alt="闭包、生成器、上下文管理器与 asyncio 的不同状态边界" loading="lazy" /></button></div>
  <figcaption><div align="center">闭包保存词法环境，生成器保存暂停位置，上下文管理器定义资源退出协议。</div></figcaption>
</figure>
</div>

## 四、with：资源退出如何从 try/finally 变成协议

打开文件时，需要确保即使中途发生异常也能执行关闭逻辑：

```python
f = open("example.txt", "r", encoding="utf-8")
try:
    content = f.read()
finally:
    f.close()
```

`with` 提供更紧凑的表达：

```python
with open("example.txt", "r", encoding="utf-8") as f:
    content = f.read()
```

上下文管理器遵循 `__enter__()`、`__exit__(exc_type, exc, traceback)` 协议。进入作用域时建立或获取资源，退出时执行清理；`__exit__` 的返回值还关系到异常是否被抑制。

```python
class Managed:
    def __init__(self, suppress_format_error):
        self.suppress_format_error = suppress_format_error

    def __enter__(self):
        print("enter")
        return self

    def __exit__(self, exc_type, exc, traceback):
        print("exit")
        return self.suppress_format_error and exc_type is ValueError

for suppress in (False, True):
    try:
        with Managed(suppress):
            int("invalid")
        print("continued")
    except ValueError:
        print("caught outside")
```

两轮都会打印 `enter`、`exit`：清理照常执行。第一轮 `__exit__()` 返回 `False`，异常传给外层，打印 `caught outside`；第二轮返回 `True`，只抑制这个例子里的 `ValueError`，程序从 `with` 后继续，打印 `continued`。

如果 `__enter__()` 自身抛出异常，代码块不会执行，`__exit__()` 也不会被自动调用；获取了一部分资源后的回滚，需要由进入逻辑自己负责。反过来，只要 `__enter__()` 成功返回，即使随后把返回值赋给 `as` 后面的目标时报错，也会执行 `__exit__()`。

退出 `with` 也不等于销毁对象。文件对象可能还在，但文件已经关闭；事务退出时可能提交或回滚，取决于上下文管理器的实现。

<div align="center" class="asb-figure-wrap">
<figure class="asb-figure" style="--asb-figure-width: 620px">
  <div align="center"><button class="asb-zoom-trigger" type="button" aria-label="放大：with 进入使用退出与异常处理"><img width="620" height="381" src="../public/diagrams/python-context-lifecycle.svg" alt="with 进入使用退出与异常处理" loading="lazy" /></button></div>
  <figcaption><div align="center"><code>__enter__()</code> 成功后获得资源；<code>__exit__()</code> 负责收尾，返回真值可抑制代码块抛出的异常。</div></figcaption>
</figure>
</div>

## 五、async with：清理自身也可能需要等待

有些资源的获取和释放需要执行 I/O，例如建立网络连接、提交异步数据库事务或关闭远程 Session。此时使用实现了 `__aenter__`、`__aexit__` 的异步上下文管理器：

```python
import asyncio

class AsyncResource:
    async def __aenter__(self):
        await asyncio.sleep(0)
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await asyncio.sleep(0)
        return False

async def main():
    async with AsyncResource():
        print("using resource")

asyncio.run(main())
```

与普通 `with` 不同，异步上下文管理器的进入与退出都可以挂起。这也引入取消处理问题：进入成功后，由退出方法负责释放资源；如果异常或取消发生在进入方法本身，获取了一半的资源仍要由进入方法自行收尾。任务所有权与取消传播见[《Python 并发模型》](./python-concurrency-runtime.md)。

## 六、总结：语法背后是不同的生命周期

<table align="center">
<thead>
<tr><th scope="col">机制</th><th scope="col">保留什么、何时使用</th></tr>
</thead>
<tbody>
<tr><th scope="row">装饰器</th><td>保留包装函数和它引用的状态；调用被装饰函数时执行包装逻辑。常用于计时、日志和权限检查。</td></tr>
<tr><th scope="row">闭包</th><td>保留被捕获的外层绑定；调用内部函数时可以读写这些绑定。常用于配置和小型状态。</td></tr>
<tr><th scope="row">生成器</th><td>保留局部变量和暂停位置；下一次 <code>next()</code> 或 <code>send()</code> 继续执行。常用于流式迭代。</td></tr>
<tr><th scope="row"><code>with</code></th><td>进入时获取资源，退出时清理。常用于文件、锁和事务。</td></tr>
<tr><th scope="row"><code>async with</code></th><td>进入和退出都可等待异步操作。常用于网络会话和异步连接。</td></tr>
</tbody>
</table>

回到 `timer`：闭包留着原函数，包装函数在调用时运行，`finally` 在这次调用结束时收尾。如果用生成器逐行读文件，生成器只负责记住读到哪一行。让调用方用 `with open(...)` 包住迭代，提前 `break` 后退出这个作用域，文件才会按退出协议关闭；不要把停止迭代本身当成关文件。

## 参考资料

- [函数定义和 with 语句](https://docs.python.org/3/reference/compound_stmts.html)
- [functools.wraps](https://docs.python.org/3/library/functools.html#functools.wraps)
- [yield 表达式与生成器方法](https://docs.python.org/3/reference/expressions.html#yield-expressions)
