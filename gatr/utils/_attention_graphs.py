"""Opt-in bounded capture of geometric attention assembly and its derivative.

SM75 retains the existing large-token implementation. SM90 can capture the
existing guarded centered attention; every guard is checked before returning
outputs or gradients. Record state is private and is excluded from checkpoints.
"""
import copy
import os
import threading
from functools import partial

import torch
from xformers.ops.fmha.attn_bias import BlockDiagonalMask
from gatr.primitives import _compensated_attention as comp
from gatr.utils import fused_cuda
from . import _attention_graph_context as context

_MODE = os.environ.get("GATR_ATTENTION_GRAPH_MODE", "auto")
if _MODE not in ("auto", "native", "centered", "off"):
    raise ValueError("GATR_ATTENTION_GRAPH_MODE must be auto, native, centered or off")
STREAMS = {}


def _eager(owner, *values, attention_mask=None):
    return owner._forward_eager(*values, attention_mask=attention_mask)


def _eligible(owner, values):
    from gatr.primitives.attention import _lin_square_normalizer, _ATTENTION_BACKEND
    from gatr.layers.attention.attention import GeometricAttention

    q_mv, k_mv, v_mv, q_s, k_s, v_s = values
    if (
        torch.compiler.is_compiling()
        or _MODE == "off"
        or type(owner) is not GeometricAttention
        or not isinstance(q_mv, torch.Tensor)
        or not q_mv.is_cuda
        or not fused_cuda.enabled("attention_graph", q_mv.device)
    ):
        return False
    if (
        not all(
            isinstance(t, torch.Tensor)
            and t.is_cuda
            and t.dtype == torch.float32
            and t.numel()
            and t.device == q_mv.device
            for t in values
        )
        or _ATTENTION_BACKEND != "compensated_backward"
        or q_mv.ndim not in (4, 5)
        or q_s.ndim != q_mv.ndim - 1
        or q_mv.shape[-4] != 4
        or (q_mv.ndim == 5 and q_mv.shape[0] != 1)
        or not torch.is_grad_enabled()
        or torch.is_autocast_enabled("cuda")
        or torch.cuda.is_current_stream_capturing()
        or torch.are_deterministic_algorithms_enabled()
        or torch._C._are_functorch_transforms_active()
        or torch.get_float32_matmul_precision() != "highest"
        or torch.backends.cuda.matmul.allow_tf32
        or not isinstance(owner.normalizer, partial)
        or owner.normalizer.func is not _lin_square_normalizer
        or owner.normalizer.args
        or set(owner.normalizer.keywords) != {"epsilon"}
        or not isinstance(owner.normalizer.keywords["epsilon"], (int, float))
        or any(p.device != q_mv.device or p.dtype != torch.float32 for p in owner.parameters())
        or any(
            m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
            for m in owner.modules()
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
    ):
        return False
    return True


class Record:
    def __init__(self, owner, values, mask, approximate, cache_plan):
        self.owner, self.parameters, self.mask = owner, tuple(owner.parameters()), mask
        self.stream = torch.cuda.current_stream(values[0].device).cuda_stream
        self.approximate, self.cache_plan = approximate, cache_plan
        self.lock = threading.RLock()
        self.generation, self.current = 0, 0
        self.inputs = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in values)
        aliases = {id(p): p.detach().requires_grad_(p.requires_grad) for p in self.parameters}
        capture_parameters = tuple(aliases[id(p)] for p in self.parameters)
        capture_module = copy.deepcopy(owner, memo=aliases)
        self.targets = tuple(t for t in (*self.inputs, *capture_parameters) if t.requires_grad)
        self.gradient_layout = None
        self.backward_flags = []

        def forward():
            flags = []
            token = context.FLAGS.set(flags if approximate else None)
            backward_token = context.BACKWARD_FLAGS.set(
                self.backward_flags if approximate else None
            )
            native_token = context.MODE.set("centered" if approximate else "native")
            cache_token = context.CACHE_PLAN.set(cache_plan)
            try:
                with torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
                    out = _eager(capture_module, *self.inputs, attention_mask=mask)
                return out, torch.cat(flags).all() if flags else None
            finally:
                context.CACHE_PLAN.reset(cache_token)
                context.BACKWARD_FLAGS.reset(backward_token)
                context.MODE.reset(native_token)
                context.FLAGS.reset(token)

        def backward():
            flags = self.backward_flags
            flags.clear()
            token = context.FLAGS.set(flags if approximate else None)
            native_token = context.MODE.set("centered" if approximate else "native")
            try:
                out = torch.autograd.grad(
                    self.outputs, self.targets, self.upstream, retain_graph=True, allow_unused=True
                )
                self.gradient_layout = [None if t is None else (t.shape, t.numel()) for t in out]
                packed = torch.cat([t.reshape(-1) for t in out if t is not None])
                return packed, torch.cat(flags).all() if flags else None
            finally:
                context.MODE.reset(native_token)
                context.FLAGS.reset(token)

        device = values[0].device
        if device not in STREAMS:
            STREAMS[device] = torch.cuda.Stream(device=device)
        stream, current = STREAMS[device], torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream), torch.enable_grad():
            for _ in range(3):
                self.outputs, self.forward_flag = forward()
                self.upstream = tuple(torch.ones_like(t) * 1e-8 for t in self.outputs)
                self.packed, self.backward_flag = backward()
        current.wait_stream(stream)
        torch.cuda.synchronize(device)
        self.forward_graph, self.backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward_graph, stream=stream), torch.enable_grad():
            self.outputs, self.forward_flag = forward()
        stream.wait_stream(current)
        with torch.cuda.graph(self.backward_graph, stream=stream), torch.enable_grad():
            self.packed, self.backward_flag = backward()

    def forward(self, values):
        with self.lock, torch.no_grad():
            for a, b in zip(self.inputs, values):
                a.copy_(b)
            self.forward_graph.replay()
            self.generation += 1
            self.current = self.generation
            return (
                tuple(t.clone() for t in self.outputs),
                self.forward_flag is None or bool(self.forward_flag),
                self.generation,
            )

    def backward(self, values, upstream, generation):
        with self.lock, torch.no_grad():
            if self.current != generation:
                for a, b in zip(self.inputs, values):
                    a.copy_(b)
                self.forward_graph.replay()
                self.current = generation
                if self.forward_flag is not None and not bool(self.forward_flag):
                    return None
            for a, b in zip(self.upstream, upstream):
                a.copy_(b)
            self.backward_graph.replay()
            if self.backward_flag is not None and not bool(self.backward_flag):
                return None
            owned = self.packed.clone()
            parts = []
            offset = 0
            for item in self.gradient_layout:
                if item is None:
                    parts.append(None)
                else:
                    shape, count = item
                    parts.append(owned[offset : offset + count].view(shape))
                    offset += count
            return parts


def native_outputs(owner, values, mask, higher=False):
    token = context.MODE.set("math" if higher else "native")
    try:
        return _eager(owner, *values, attention_mask=mask)
    finally:
        context.MODE.reset(token)


class Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, record, *tensors):
        ctx.set_materialize_grads(False)
        ctx.record = record
        ctx.save_for_backward(*tensors)
        out, ctx.valid, ctx.generation = record.forward(tensors[:6])
        if ctx.valid:
            comp._COUNTS["full_attention_graph_forward"] += 1
            return out
        comp._COUNTS["full_attention_native_forward"] += 1
        with torch.enable_grad():
            out = native_outputs(record.owner, tensors[:6], record.mask)
        return tuple(t.detach() for t in out)

    @staticmethod
    def backward(ctx, *upstream):
        values = ctx.saved_tensors
        record = ctx.record
        higher = torch.is_grad_enabled()
        grads = None
        if (
            not higher
            and ctx.valid
            and all(t is not None for t in upstream)
            and torch.cuda.current_stream(values[0].device).cuda_stream == record.stream
        ):
            grads = record.backward(values[:6], upstream, ctx.generation)
        if grads is None:
            with torch.enable_grad():
                views = [v.view_as(v) if v.requires_grad else v for v in values]
                local = copy.deepcopy(
                    record.owner, memo={id(p): v for p, v in zip(record.parameters, views[6:])}
                )
                out = native_outputs(local, views[:6], record.mask, higher=higher)
                active = [(a, b) for a, b in zip(out, upstream) if b is not None]
                targets = [v for v, n in zip(views, ctx.needs_input_grad[1:]) if n]
                grads = torch.autograd.grad(
                    [a for a, b in active],
                    targets,
                    [b for a, b in active],
                    create_graph=higher,
                    allow_unused=True,
                )
            comp._COUNTS["full_attention_native_backward"] += 1
        else:
            comp._COUNTS["full_attention_graph_backward"] += 1
        it = iter(grads)
        return (None,) + tuple(next(it) if needed else None for needed in ctx.needs_input_grad[1:])


def graph_forward(self, q_mv, k_mv, v_mv, q_s, k_s, v_s, attention_mask=None):
    from ._attention_graph_context import checkpointed

    if checkpointed(self):
        return None
    values = (q_mv, k_mv, v_mv, q_s, k_s, v_s)
    if not _eligible(self, values):
        return None
    if attention_mask is None:
        starts = ([0, q_mv.shape[-3]], [0, k_mv.shape[-3]])
    elif type(attention_mask) is BlockDiagonalMask:
        starts = (attention_mask.q_seqinfo.seqstart_py, attention_mask.k_seqinfo.seqstart_py)
    else:
        return None
    if (
        len(starts[0]) != len(starts[1])
        or len(starts[0]) < 2
        or starts[0][0] != 0
        or starts[1][0] != 0
        or starts[0][-1] != q_mv.shape[-3]
        or starts[1][-1] != k_mv.shape[-3]
    ):
        return None
    smallest = min(
        min(b - a, d - c) for a, b, c, d in zip(starts[0], starts[0][1:], starts[1], starts[1][1:])
    )
    if smallest <= 0:
        return None
    mode = _MODE
    if (
        mode == "auto"
        and torch.cuda.get_device_capability(q_mv.device) == (7, 5)
        and smallest >= comp._MIN_TOKENS
    ):
        return None
    if mode == "auto":
        # Measured SM90 runs favor captured Native attention over guarded
        # high/low kernels. SM75 keeps those kernels for large token pools.
        mode = "native"
    approximate = (
        smallest >= comp._MIN_TOKENS
        and mode != "native"
        and q_mv.shape[-2] in (4, 8)
        and q_s.shape[-1] == 4 * q_mv.shape[-2]
        and comp._FORWARD_POLICY in ("cached", "streaming")
        and comp._RANGE_POLICY == "signal_budget"
        and comp._WORD_ONLY
        and comp._CENTERED_FORWARD
    )
    cache_plan = approximate and comp._QUERY_BLOCK == 0 and comp._CACHE_ENABLED
    key = (
        tuple((t.shape, t.stride(), t.requires_grad) for t in values),
        tuple(map(tuple, starts)),
        type(attention_mask),
        self.training,
        tuple(sorted(self.normalizer.keywords.items())),
        tuple((p.data_ptr(), p.requires_grad) for p in self.parameters()),
        comp._QUERY_BLOCK,
        approximate,
        cache_plan,
        q_mv.device,
        torch.cuda.current_stream(q_mv.device).cuda_stream,
        threading.get_ident(),
    )
    cache = self.__dict__.setdefault("_geometric_graph_cache", {})
    failed = self.__dict__.setdefault("_geometric_graph_failed", set())
    if key in failed:
        return None
    from gatr.utils.cuda_graphs import _CAPTURE_LOCK

    with _CAPTURE_LOCK:
        record = cache.get(key)
        if record is None:
            regions = [
                4 * q_mv.shape[-4] * (b - a) * (d - c)
                for a, b, c, d in zip(starts[0], starts[0][1:], starts[1], starts[1][1:])
            ]
            estimate = (
                3 * sum(regions)
                if cache_plan
                else (
                    2
                    * max(
                        4 * q_mv.shape[-4] * min(b - a, comp._QUERY_BLOCK or b - a) * (d - c)
                        for a, b, c, d in zip(starts[0], starts[0][1:], starts[1], starts[1][1:])
                    )
                    if approximate
                    else 0
                )
            )
            estimate += 32 * sum(t.numel() for t in values)
            free, total = torch.cuda.mem_get_info(q_mv.device)
            planned = comp._CACHE_MEMORY_MB * 1024**2 or total
            available = min(free, planned - torch.cuda.memory_allocated(q_mv.device))
            if available - estimate < comp._CACHE_RESERVE_MB * 1024**2:
                comp._COUNTS["full_attention_native_budget"] += 1
                return None
            try:
                record = Record(self, values, attention_mask, approximate, cache_plan)
            except (torch.cuda.OutOfMemoryError, context.CaptureDeclined) as error:
                error.__traceback__ = None
                failed.add(key)
                return None
            if len(cache) >= 2:
                cache.pop(next(iter(cache)))
            cache[key] = record
    return Replay.apply(record, *values, *record.parameters)
