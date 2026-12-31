"""CUDA Graph：显式开关 + 捕获/回放 + 按签名 LRU 缓存。

为什么在 runtime 层：models（astraf0/hubert/synthesizer）和 pipeline（features/
synthesis/pitch）都要用图加速，而依赖规则禁止它们互为依赖——唯一的共同
下层是 runtime。

为什么 purge/clear 要强制 GC + 同步 + empty_cache：`_CapturedCall` 持有
CUDAGraph 实例和静态输入/输出张量，仅 delattr 不会立即释放 GPU 资源，Python
GC 可能延迟回收。此时新捕获的图可能复用旧静态张量的内存地址，导致新旧图
数据竞争——表现为快速 stop/start 后声音沙哑或输出全零。

为什么用 RuntimeOptions 显式对象而非环境变量：拿 RVC_CUDA_GRAPH /
RVC_CUDA_GRAPH_MAX_CACHE 之类的环境变量做进程内通信，会对 import 顺序敏感、
可测试性差。开关由 device.RuntimeDeviceConfig 持有并一次性下发到本模块
（configure_cuda_graph），调用方一律经 run_cuda_graph/cuda_graph_enabled
读取，不触碰进程环境。
"""
import gc
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch

# 图缓存条目上限。合成器要为每个 formant 档位各持一张图（输出形状不同），档位数
# 随块时长增长：250ms 块 10 档、500ms 块 17 档。上限若小于档位数，预捕获的图会被
# LRU 互相淘汰，运行中拖滑条又退回现场捕获。取 32 留出余量；条目只在真的捕获时才
# 占显存，闲置容量本身不花任何 GPU 内存。
DEFAULT_GRAPH_CACHE_SIZE = 32


@dataclass(frozen=True)
class RuntimeOptions:
    """CUDA Graph 运行时选项（由入口层显式构造，禁用环境变量通道）。"""
    use_cuda_graph: bool = True
    graph_cache_size: int = DEFAULT_GRAPH_CACHE_SIZE


class _ActiveGraphOptions:
    """进程内唯一生效选项的显式持有者（取代裸模块全局）。

    写入仅经 configure_cuda_graph（RuntimeDeviceConfig 初始化时调用一次），
    其余代码只经 get() 读取。以结构（唯一持有者 + 唯一写入口）承载
    「进程内单点」契约，而非仅靠注释维持；显式单点优于散落的环境变量读写。
    """
    __slots__ = ("_value",)

    def __init__(self) -> None:
        self._value: RuntimeOptions | None = None

    def apply(self, options: RuntimeOptions) -> None:
        """写入当前生效选项（唯一写入口）。"""
        self._value = options

    def get(self) -> RuntimeOptions | None:
        """读取当前生效选项（未配置前为 None）。"""
        return self._value


_active_options = _ActiveGraphOptions()


def _device_type(device: torch.device | str) -> str:
    if isinstance(device, torch.device):
        return device.type
    return str(device).split(":", 1)[0].lower()


def configure_cuda_graph(device: torch.device | str,
                         options: RuntimeOptions | None = None) -> bool:
    """下发运行时选项并探测设备。返回 CUDA Graph 是否实际启用。

    本函数是生效选项的唯一写入口；重复调用以最后一次为准。
    """
    opts = options or RuntimeOptions()
    enabled = (
        opts.use_cuda_graph
        and _device_type(device) == "cuda"
        and torch.cuda.is_available()
    )
    _active_options.apply(RuntimeOptions(
        use_cuda_graph=enabled,
        graph_cache_size=max(1, int(opts.graph_cache_size)),
    ))
    return enabled


def cuda_graph_enabled(device: torch.device | str) -> bool:
    """判断 CUDA Graph 是否对给定设备生效。"""
    opts = _active_options.get()
    return (
        opts is not None
        and opts.use_cuda_graph
        and _device_type(device) == "cuda"
        and torch.cuda.is_available()
    )


def _clone_output(value: Any) -> Any:
    """深拷贝图输出：张量 clone、容器逐元素递归，其余原样返回。"""
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_clone_output(item) for item in value)
    if isinstance(value, list):
        return [_clone_output(item) for item in value]
    return value


def _tensor_signature(tensor: torch.Tensor) -> tuple:
    return (
        tuple(tensor.shape),
        tuple(tensor.stride()),
        tensor.dtype,
        tensor.device,
        bool(tensor.requires_grad),
    )


class _CapturedCall:
    """单次 CUDA Graph capture + replay。

    硬规则（教训）：
    - 捕获期间遇到任何设备同步（.item()、被 Python if 取真值的张量比较、
      数据依赖 shape 分支等）都会失败——被捕获的 function 必须满足此前提。
    - 张量走静态输入参数（capture 前 copy_ 拷入，replay 时更新）；
      Python 标量被闭包固化进图，replay 无法改写——标量有变化时调用方
      必须把它编进 cache key（run_cuda_graph 的 namespace）触发重新捕获。
    """

    def __init__(self, function: Callable[..., Any],
                 inputs: tuple[torch.Tensor, ...]) -> None:
        self.lock = threading.RLock()
        # inference_mode 是线程上下文状态，与创建算子无关——在 inference_mode 内
        # 调用 torch.empty/empty_like 仍产出 inference tensor，导致模式外 replay 时
        # static.copy_() 抛 RuntimeError。用 inference_mode(False) 显式退出，
        # 确保静态输入和图输出始终是普通张量，replay 不受调用方模式影响。
        with torch.inference_mode(False):
            self.inputs = tuple(torch.empty_like(value) for value in inputs)
            for static, value in zip(self.inputs, inputs):
                static.copy_(value)
            device = self.inputs[0].device
            current = torch.cuda.current_stream(device)
            warmup = torch.cuda.Stream(device=device)
            warmup.wait_stream(current)
            with torch.cuda.stream(warmup), torch.no_grad():
                for _ in range(3):
                    output = function(*self.inputs)
            current.wait_stream(warmup)
            torch.cuda.synchronize(device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph), torch.no_grad():
                self.output = function(*self.inputs)
        self.done_event: torch.cuda.Event | None = None
        del output

    def replay(self, inputs: tuple[torch.Tensor, ...]) -> Any:
        with self.lock:
            # 同 __init__：inference_mode(False) 确保 copy_ 和 clone_output 产出普通张量
            with torch.inference_mode(False):
                stream = torch.cuda.current_stream(self.inputs[0].device)
                if self.done_event is not None:
                    stream.wait_event(self.done_event)
                for static, value in zip(self.inputs, inputs):
                    static.copy_(value, non_blocking=True)
                self.graph.replay()
                output = _clone_output(self.output)
                self.done_event = torch.cuda.Event(blocking=False)
                self.done_event.record(stream)
                return output


class _GraphCache:
    """按签名缓存 CUDA Graph，支持 LRU 淘汰。"""

    def __init__(self) -> None:
        self.entries: OrderedDict[tuple, _CapturedCall] = OrderedDict()
        self.lock = threading.RLock()
        opts = _active_options.get()
        self.max_entries = (
            opts.graph_cache_size if opts is not None
            else DEFAULT_GRAPH_CACHE_SIZE
        )

    def run(self, key: tuple, function: Callable[..., Any],
            inputs: tuple[torch.Tensor, ...]) -> Any:
        signature = key + tuple(_tensor_signature(value) for value in inputs)
        with self.lock:
            entry = self.entries.get(signature)
            if entry is None:
                entry = _CapturedCall(function, inputs)
                self.entries[signature] = entry
                while len(self.entries) > self.max_entries:
                    _, evicted = self.entries.popitem(last=False)
                    # 与 _release_caches 同标准：淘汰前取一次 entry 锁，等待在途
                    # 回放结束。当前单推理线程下不可触发，但不能把正确性寄托在
                    # 调用方纪律上（多线程回放时 popitem 会让 CUDAGraph 与仍在
                    # 执行的 kernel 同时存在）。
                    with evicted.lock:
                        pass
            else:
                self.entries.move_to_end(signature)
        return entry.replay(inputs)


def run_cuda_graph(owner: Any, namespace: str, function: Callable[..., Any],
                   *inputs: torch.Tensor) -> Any:
    """CUDA Graph 入口：已缓存则 replay，未缓存则 capture。"""
    if not inputs or not cuda_graph_enabled(inputs[0].device):
        return function(*inputs)
    cache = getattr(owner, "_rvc_cuda_graph_cache", None)
    if cache is None:
        cache = _GraphCache()
        setattr(owner, "_rvc_cuda_graph_cache", cache)
    return cache.run((str(namespace),), function, tuple(inputs))


def _detach_cache(owner: Any) -> "_GraphCache | None":
    """摘下 owner 的图缓存（不回收 GPU 资源，回收统一在 purge 里做）。"""
    cache = getattr(owner, "_rvc_cuda_graph_cache", None)
    if cache is not None:
        delattr(owner, "_rvc_cuda_graph_cache")
    return cache


def _release_caches(caches: list["_GraphCache"]) -> None:
    """回收已摘下的图缓存：逐个取锁等待在途回放结束，再统一 GC + 同步 + 清缓存。

    安全点由 **entry.lock** 提供（不是 cache.lock）：`_CapturedCall.replay`
    全程持 entry.lock，所以对每个 entry 取一次锁即保证没有回放仍在引用即将
    销毁的 CUDAGraph/静态张量——这是旧图与新图内存地址不冲突的前提。
    这里必须**先 cache.lock 再逐个 entry.lock**，顺序与 `_GraphCache.run`
    的淘汰路径一致。

    **已知极小窗口（有意不改）**：`_GraphCache.run` 在 cache.lock 内取出 entry
    引用后即释放锁，随后才在锁外调用 `entry.replay`。若 release 恰好插在这两条
    语句之间，它会拿到 cache.lock、清空 entries（此时 run 手上那个 entry 已不在
    表内，故不会再对它取锁），于是 release 可能在 replay 真正开始前返回。触发
    条件是跨线程且命中几条字节码的调度间隙，而所有 purge 触发点（模型淘汰、
    release_astraf0、提取器 release）都在非回调线程；把 replay 也包进 cache.lock
    能消除窗口，但会让热路径的临界区拉长到整个回放时长，代价高于该窗口。
    """
    for cache in caches:
        with cache.lock:
            for entry in list(cache.entries.values()):
                with entry.lock:
                    pass
            cache.entries.clear()
    if not caches:
        return
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        # 释放 CUDA Graph 占用的 GPU 内存，确保新图不会复用旧内存地址
        torch.cuda.empty_cache()


def purge_cuda_graphs(*owners: Any) -> None:
    """单入口清理：摘下所有 owner 的图缓存，统一回收一次（gc+同步+empty_cache）。

    多模型切换场景（合成器+HuBERT+AstraF0 各持缓存）请用本函数替代逐个
    clear——回收序列只跑一遍，最终状态与逐个 clear 完全一致。
    """
    caches = [c for o in owners if (c := _detach_cache(o)) is not None]
    _release_caches(caches)


def clear_cuda_graph_cache(owner: Any) -> None:
    """清除单个 owner 的 CUDA Graph 缓存（purge_cuda_graphs 的单 owner 形式）。"""
    purge_cuda_graphs(owner)
