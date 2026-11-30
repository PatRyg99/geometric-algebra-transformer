"""Capture geometric feedforward forward/backward with owned output and gradient buffers."""
import copy
import os
import threading
from collections import Counter
from functools import lru_cache

import torch

_CAPTURE_LOCK = threading.RLock()
_COUNTS = Counter()
_BATCHED_INPUT_COPIES = os.environ.get("GATR_GRAPH_BATCHED_COPIES", "1") == "1"


def runtime_statistics(reset=False):
    result = dict(_COUNTS)
    if reset:
        _COUNTS.clear()
    return result


def _copy_inputs(targets, sources):
    from ._graph_copy import copy_tensors

    if _BATCHED_INPUT_COPIES and copy_tensors(targets, sources):
        _COUNTS["batched_input_copies"] += 1
        _COUNTS["removed_copy_launches"] += len(targets) - 1
        return
    for target, source in zip(targets, sources):
        target.copy_(source)


class _SharedPool:
    def __init__(self):
        self.token = torch.cuda.graph_pool_handle()
        self.owner = None
        self.recomputations = 0


@lru_cache(None)
def _shared_pool(device, stream, thread):
    # Replay work on different CUDA streams never shares scratch memory.
    return _SharedPool()


@lru_cache(None)
def _capture_stream(device):
    # Reuse one stream per device so cuBLAS does not retain a workspace per module.
    return torch.cuda.Stream(device=device)


class FeedforwardGraph:
    def __init__(self, function, inputs, parameters, training):
        from gatr.utils import fused_cuda

        from . import _graph_algebra

        self._pga_guard_flags = []
        self._pga_guard_graph = None
        self.function = function
        self.parameters = parameters
        self.training = training
        self.stream = torch.cuda.current_stream(inputs[0].device).cuda_stream
        self.shared = (
            _shared_pool(inputs[0].device, self.stream, threading.get_ident())
            if fused_cuda.enabled("mlp_graph_shared", inputs[0].device)
            else None
        )
        pool_args = {"pool": self.shared.token} if self.shared is not None else {}
        # Fresh autograd leaves sharing the live parameter storage isolate capture
        # from pre-existing eager tapes. Optimizer writes remain visible on replay.
        aliases = {id(p): p.detach().requires_grad_(p.requires_grad) for p in parameters}
        capture_parameters = tuple(aliases[id(p)] for p in parameters)
        capture_module = copy.deepcopy(function.__self__, memo=aliases)
        # Keep any non-parameter constants/caches used by captured kernels alive.
        if self.shared is not None:
            self.capture_module = capture_module

        def capture_function(*args):
            # Captured intermediates belong to the record, independent of an
            # enclosing checkpoint/offload hook. The public Function still saves
            # its inputs under the caller's hooks.
            with torch.autograd.graph.saved_tensors_hooks(
                lambda t: t, lambda t: t
            ), _graph_algebra.capture_owner(self):
                return capture_module._forward_eager(*args)

        self.inputs = tuple(
            t.detach().clone().requires_grad_(training and t.requires_grad) for t in inputs
        )
        self.targets = tuple(t for t in (*self.inputs, *capture_parameters) if t.requires_grad)
        self.forward_graph = torch.cuda.CUDAGraph()
        stream = _capture_stream(inputs[0].device)
        current = torch.cuda.current_stream(inputs[0].device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream), torch.set_grad_enabled(training):
            for _ in range(3):
                outputs = capture_function(*self.inputs)
                if training:
                    torch.autograd.grad(
                        outputs,
                        self.targets,
                        tuple(torch.ones_like(t) for t in outputs),
                        allow_unused=True,
                    )
        current.wait_stream(stream)
        torch.cuda.synchronize(inputs[0].device)
        with torch.cuda.graph(
            self.forward_graph, stream=stream, **pool_args
        ), torch.set_grad_enabled(training):
            self.outputs = capture_function(*self.inputs)
        self.counter = 0
        self.current_generation = -1
        if self.shared is not None:
            self.shared.owner = None
        if not training:
            return
        self.upstream = tuple(torch.ones_like(t) for t in self.outputs)
        self.backward_graph = torch.cuda.CUDAGraph()
        stream.wait_stream(current)
        with torch.cuda.graph(self.backward_graph, stream=stream, **pool_args):
            gradients = torch.autograd.grad(
                self.outputs,
                self.targets,
                self.upstream,
                retain_graph=self.shared is None,
                allow_unused=True,
            )
            self.packed_gradients = torch.cat([t.reshape(-1) for t in gradients if t is not None])
        self.gradient_sizes = [None if t is None else (t.shape, t.numel()) for t in gradients]
        _graph_algebra.capture_guard(self, stream)
        if self.shared is not None:
            # Backward is already captured. Releasing its eager tape makes
            # intermediate blocks reusable by subsequent records in this pool.
            self.outputs = tuple(t.detach() for t in self.outputs)

    def forward(self, inputs):
        if self.shared is not None:
            with _CAPTURE_LOCK:
                return self._forward(inputs)
        return self._forward(inputs)

    def _forward(self, inputs):
        with torch.no_grad():
            _copy_inputs(self.inputs, inputs)
        self.forward_graph.replay()
        self.counter += 1
        self.current_generation = self.counter
        if self.shared is not None:
            self.shared.owner = (id(self), self.counter)
        if self.shared is not None:
            _COUNTS["shared_forward"] += 1
        return tuple(t.clone() for t in self.outputs)

    def backward(self, inputs, upstream, generation):
        if self.shared is not None:
            with _CAPTURE_LOCK:
                return self._backward(inputs, upstream, generation)
        return self._backward(inputs, upstream, generation)

    def _backward(self, inputs, upstream, generation):
        with torch.no_grad():
            if self.current_generation != generation or (
                self.shared is not None and self.shared.owner != (id(self), generation)
            ):
                _copy_inputs(self.inputs, inputs)
                self.forward_graph.replay()
                self.current_generation = generation
                if self.shared is not None:
                    self.shared.owner = (id(self), generation)
                    self.shared.recomputations += 1
                    _COUNTS["shared_recompute"] += 1
            _copy_inputs(self.upstream, upstream)
        self.backward_graph.replay()
        if self.shared is not None:
            self.shared.owner = None
        if self.shared is not None:
            _COUNTS["shared_backward"] += 1
        owned = self.packed_gradients.clone()
        parts = []
        offset = 0
        for entry in self.gradient_sizes:
            if entry is None:
                parts.append(None)
            else:
                shape, count = entry
                parts.append(owned[offset : offset + count].reshape(shape))
                offset += count
        from ._graph_algebra import validated_gradients

        return validated_gradients(self, inputs, upstream, parts)


class GraphFeedforward(torch.autograd.Function):
    @staticmethod
    def forward(ctx, record, *tensors):
        ctx.set_materialize_grads(False)
        ctx.record = record
        ctx.save_for_backward(*tensors)
        result = record.forward(tensors[:3])
        ctx.generation = record.counter
        return result

    @staticmethod
    def backward(ctx, *upstream):
        tensors = ctx.saved_tensors
        record = ctx.record
        higher_order = torch.is_grad_enabled()
        foreign_stream = (
            record.shared is not None
            and torch.cuda.current_stream(tensors[0].device).cuda_stream != record.stream
        )
        if higher_order or any(t is None for t in upstream) or foreign_stream:
            with torch.enable_grad():
                # Differentiate local input/parameter views so a recurrent use
                # does not count the upstream path through an input twice.
                views = tuple(t.view_as(t) if t.requires_grad else t for t in tensors)
                owner = record.function.__self__
                aliases = {id(p): value for p, value in zip(owner.parameters(), views[3:])}
                local = copy.deepcopy(owner, memo=aliases)
                result = local._forward_eager(*views[:3])
                active = [(out, grad) for out, grad in zip(result, upstream) if grad is not None]
                targets = [t for t, needed in zip(views, ctx.needs_input_grad[1:]) if needed]
                values = torch.autograd.grad(
                    [out for out, _ in active],
                    targets,
                    [grad for _, grad in active],
                    create_graph=higher_order,
                    allow_unused=True,
                )
            values = iter(values)
        else:
            values = iter(record.backward(tensors[:3], upstream, ctx.generation))
        return (None,) + tuple(
            next(values) if needed else None for needed in ctx.needs_input_grad[1:]
        )


def graph_forward(module, inputs):
    """Replay an opt-in, bounded feedforward cache, or use ordinary autograd.

    Supported only on the validated FP32 CUDA stack, without dropout, hooks,
    autocast, compilation, deterministic-algorithm mode, or an enclosing capture.
    Cached graphs own intermediates and increase persistent GPU memory.
    """
    from gatr.primitives.linear import _PREPARED_WEIGHTS
    from gatr.utils import fused_cuda
    from gatr.utils._attention_graph_context import checkpointed

    function = module._forward_eager
    if not torch.compiler.is_compiling() and checkpointed(module):
        return function(*inputs)
    if (
        torch.compiler.is_compiling()
        or not all(
            isinstance(t, torch.Tensor) and t.is_cuda and t.dtype == torch.float32 and t.numel()
            for t in inputs
        )
        or module.config.s_channels is None
        or any(not c for c in module.config.s_channels)
        or not module.layers
        or len({t.device for t in inputs}) != 1
        or not fused_cuda.enabled("mlp_graph", inputs[0].device)
        or not fused_cuda.enabled("views", inputs[0].device)
        or _PREPARED_WEIGHTS.get() is not None
        or torch.are_deterministic_algorithms_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch._C._are_functorch_transforms_active()
        or torch.cuda.is_current_stream_capturing()
        or any(
            m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
            for m in module.modules()
        )
        or any(
            getattr(torch.nn.modules.module, name, {})
            for name in (
                "_global_forward_hooks",
                "_global_forward_pre_hooks",
                "_global_backward_hooks",
                "_global_backward_pre_hooks",
            )
        )
        or any(
            (isinstance(m, torch.nn.Dropout) and m.p > 0 and m.training)
            or (type(m).__name__ == "GradeDropout" and m._dropout_prob > 0 and m.training)
            for m in module.modules()
        )
    ):
        return function(*inputs)
    if fused_cuda.enabled("mlp_graph_sparse", inputs[0].device):
        from ._graph_algebra import capture_fits

        if not capture_fits(module, inputs):
            _COUNTS["native_pga_workspace_fallback"] += 1
            return function(*inputs)
    parameters = tuple(module.parameters())
    if any(t.device != inputs[0].device or t.dtype != torch.float32 for t in parameters):
        return function(*inputs)
    training = torch.is_grad_enabled() and any(t.requires_grad for t in (*inputs, *parameters))
    stream = torch.cuda.current_stream(inputs[0].device).cuda_stream
    key = (
        training,
        module.training,
        tuple(
            (
                id(m),
                m.training,
                id(type(m).forward),
                id(getattr(m, "gated_nonlinearity", None)),
                id(getattr(m, "scalar_nonlinearity", None)),
                getattr(m, "_dropout_prob", None),
            )
            for m in module.modules()
        ),
        tuple((t.shape, t.stride(), t.dtype, t.device, t.requires_grad) for t in inputs),
        tuple((t.data_ptr(), t.requires_grad) for t in parameters),
        fused_cuda._REQUESTED,
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        stream,
        threading.get_ident(),
    )
    cache = module.__dict__.setdefault("_cuda_graph_cache", {})
    with _CAPTURE_LOCK:
        record = cache.get(key)
        if record is None:
            if fused_cuda._portable_cuda_supported(inputs[0].device):
                if not _portable_capture_fits(module, inputs):
                    _COUNTS["portable_memory_fallback"] += 1
                    return function(*inputs)
            # Live autograd contexts retain their records after cache eviction.
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            record = FeedforwardGraph(function, inputs, parameters, training)
            cache[key] = record
    if not training:
        return record.forward(inputs)
    return GraphFeedforward.apply(record, *inputs, *parameters)


def _portable_capture_fits(module, inputs):
    """Bound persistent Native PGA scratch and leave room for ordinary backward."""
    from gatr.primitives import _compensated_attention as attention
    from . import _graph_algebra

    if not _graph_algebra.capture_fits(module, inputs):
        return False
    device = inputs[0].device
    free, capacity = torch.cuda.mem_get_info(device)
    budget = attention._CACHE_MEMORY_MB * 1024**2 or capacity
    available = min(free, budget - torch.cuda.memory_allocated(device))
    first = module.layers[0]
    rows = 0
    if hasattr(first, "linear_left"):
        x = inputs[0]
        positions = x.numel() // (x.shape[-2] * 16)
        rows = positions * first.linear_left.weight.shape[0]
    estimate = 2 * rows * 16 * 16 * 4 + 8 * sum(t.numel() for t in inputs)
    return available - estimate >= attention._CACHE_RESERVE_MB * 1024**2


def clear_cuda_graph_cache(module):
    """Release cached records; live autograd contexts keep their records until backward ends."""
    for child in module.modules():
        child.__dict__.pop("_cuda_graph_cache", None)
        child.__dict__.pop("_geometric_graph_cache", None)
        child.__dict__.pop("_geometric_graph_failed", None)
