"""Optional replay of caller-selected, static transformer blocks.

The context preserves module instances, call signatures and state-dict keys.
It does not replace the application's architecture. Unsupported calls use the
original forward. Capture state lives outside the modules and is released when
the context closes; outstanding autograd tapes retain their own records.
"""
import copy
import json
import os
import sys
from collections import Counter
from contextlib import contextmanager, nullcontext
from functools import wraps
from types import MethodType
import threading
from weakref import WeakKeyDictionary

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from . import _attention_graph_context as execution, _graph_algebra as algebra, fused_cuda
from .cuda_graphs import _CAPTURE_LOCK, _capture_stream, _copy_inputs

_REGISTRY = WeakKeyDictionary()
_COUNTS = Counter()
_LOGGED = set()


@contextmanager
def _rng_scope(state, device):
    if state is None:
        yield
    else:
        with torch.random.fork_rng(devices=[device]):
            torch.cuda.set_rng_state(state, device)
            yield


def runtime_statistics(reset=False):
    result = dict(_COUNTS)
    early = sys.modules.get("gatr.utils._early_guard")
    if early is not None:
        result.update({"early_guard_" + key: value for key, value in early.COUNTS.items()})
    if reset:
        _COUNTS.clear()
        if early is not None:
            early.COUNTS.clear()
    return result


def _static(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return type(value), value
    if type(value) is BlockDiagonalMask:
        return type(value), tuple(value.q_seqinfo.seqstart_py), tuple(value.k_seqinfo.seqstart_py)
    raise ValueError("Unsupported static replay argument")


def _clone(owner, original, memo):
    from gatr.layers.attention.attention import GeometricAttention
    from gatr.layers.linear import EquiLinear
    from gatr.layers.mlp.mlp import GeoMLP

    local = copy.deepcopy(owner, memo=memo)
    for source, child in zip(owner.modules(), local.modules()):
        state = _REGISTRY.get(source)
        if state is not None:
            child.forward = MethodType(state.original.__func__, child)
        if type(child) in (GeoMLP, GeometricAttention):
            child.forward = child._forward_eager
        elif type(child) is EquiLinear:
            child.forward = MethodType(EquiLinear.forward, child)
    local.forward = MethodType(original.__func__, local)
    return local


class _Record:
    def __init__(self, state, leaves, spec, plan):
        self.state, self.spec = state, spec
        self.plan = plan
        self.parameters = tuple(state.module.parameters())
        self.tensor_slots = [i for i, t in enumerate(leaves) if isinstance(t, torch.Tensor)]
        self.static = [None if isinstance(t, torch.Tensor) else t for t in leaves]
        values = tuple(leaves[i] for i in self.tensor_slots)
        self.inputs = tuple(
            t.detach().clone(memory_format=torch.preserve_format).requires_grad_(t.requires_grad)
            for t in values
        )
        if any(a.stride() != b.stride() for a, b in zip(values, self.inputs)):
            raise ValueError("Replay cannot preserve this input layout")
        self.input_count = len(values)
        self.stream = torch.cuda.current_stream(values[0].device).cuda_stream
        self.lock = threading.RLock()
        self.generation, self.current = 0, -1
        self.pool, self.pool_stack, self.capture_rank = state.controller.pool(values[0].device)
        self.buffers = tuple(state.module.buffers())
        self.buffer_metadata = tuple(
            (b.shape, b.stride(), b.dtype, b.device, b.requires_grad) for b in self.buffers
        )
        aliases = {id(p): p.detach().requires_grad_(p.requires_grad) for p in self.parameters}
        capture_parameters = tuple(aliases[id(p)] for p in self.parameters)
        aliases.update({id(b): b.detach().clone() for b in self.buffers})
        self.local = _clone(state.module, state.original, aliases)
        self.all_targets = (*self.inputs, *capture_parameters)
        self.targets = tuple(t for t in self.all_targets if t.requires_grad)
        self._pga_guard_flags, self._pga_guard_graph = [], None
        self.early_guards = state.controller.early_guards
        if self.early_guards:
            from ._early_guard import GuardFlags

            self.forward_flags = GuardFlags("forward")
            self.backward_flags = GuardFlags("backward")
        else:
            self.forward_flags, self.backward_flags = [], []
        self.decisions = []

        def operation():
            self.forward_flags.clear()
            self.backward_flags.clear()
            self.decisions.clear()
            choices = execution.CHOICES.set(self.decisions)
            mode = execution.MODE.set(
                "centered_auto" if plan["attention"] == "auto" else plan["attention"]
            )
            flags = execution.FLAGS.set(self.forward_flags)
            backward = execution.BACKWARD_FLAGS.set(self.backward_flags)
            from gatr.primitives import _compensated_attention as attention

            cache_token = execution.CACHE_PLAN.set(plan["cache"])
            try:
                with state.controller.capture_context(), algebra.capture_owner(
                    self
                ), torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t):
                    result = self._call(self.local, self.inputs)
                flattened, self.output_spec = tree_flatten(result)
                self.output_slots = [
                    i for i, t in enumerate(flattened) if isinstance(t, torch.Tensor)
                ]
                self.output_static = [None if isinstance(t, torch.Tensor) else t for t in flattened]
                for t in self.output_static:
                    _static(t)
                out = tuple(flattened[i] for i in self.output_slots)
                self.active_outputs = tuple(i for i, t in enumerate(out) if t.requires_grad)
                if not self.active_outputs:
                    raise ValueError("Replay has no differentiable outputs")
                return out, torch.cat(self.forward_flags).all() if self.forward_flags else None
            finally:
                execution.CACHE_PLAN.reset(cache_token)
                execution.BACKWARD_FLAGS.reset(backward)
                execution.FLAGS.reset(flags)
                execution.MODE.reset(mode)
                execution.CHOICES.reset(choices)

        def derivative():
            self.backward_flags.clear()
            outputs = tuple(self.outputs[i] for i in self.active_outputs)
            gradients = torch.autograd.grad(
                outputs, self.targets, self.upstream, retain_graph=True, allow_unused=True
            )
            self.gradient_layout = [None if t is None else (t.shape, t.numel()) for t in gradients]
            return (
                torch.cat([t.reshape(-1) for t in gradients if t is not None]),
                torch.cat(self.backward_flags).all() if self.backward_flags else None,
            )

        device = values[0].device
        buffer_state = tuple((id(b), b._version) for b in self.local.buffers())
        input_versions = tuple(t._version for t in self.inputs)
        stream, current = _capture_stream(device), torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.random.fork_rng(devices=[device]), torch.cuda.stream(
            stream
        ), torch.enable_grad():
            cpu_rng, cuda_rng = torch.get_rng_state(), torch.cuda.get_rng_state(device)
            for _ in range(3):
                self.outputs, self.forward_flag = operation()
                self.upstream = tuple(
                    torch.ones_like(self.outputs[i]) * 1e-8 for i in self.active_outputs
                )
                derivative()
            cpu_stochastic = not torch.equal(cpu_rng, torch.get_rng_state())
            self.stochastic = not torch.equal(cuda_rng, torch.cuda.get_rng_state(device))
        current.wait_stream(stream)
        torch.cuda.synchronize(device)
        if cpu_stochastic or (self.stochastic and not state.controller.stochastic_replay):
            raise execution.CaptureDeclined("Replay requires deterministic operations")
        if buffer_state != tuple(
            (id(b), b._version) for b in self.local.buffers()
        ) or input_versions != tuple(t._version for t in self.inputs):
            raise execution.CaptureDeclined("Replay requires read-only inputs and buffers")
        if self.early_guards:
            self.forward_flags.prepare(device, True)
            self.backward_flags.prepare(device, True)
        self.forward_graph, self.backward_graph = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(
            self.forward_graph, stream=stream, pool=self.pool
        ), torch.enable_grad():
            self.outputs, self.forward_flag = operation()
        stream.wait_stream(current)
        with torch.cuda.graph(
            self.backward_graph, stream=stream, pool=self.pool
        ), torch.enable_grad():
            self.packed, self.backward_flag = derivative()
        algebra.capture_guard(self, stream)
        if self.early_guards:
            self.forward_flags.finalize()
            self.backward_flags.finalize(separate_guard=self._pga_guard_graph is not None)

    def unchanged_buffers(self):
        """An identical checkpoint reload need not rebuild the CUDA graphs."""
        current = tuple(self.state.module.buffers())
        local = tuple(self.local.buffers())
        if len(current) != len(self.buffers) or len(local) != len(current):
            return False
        metadata = tuple((b.shape, b.stride(), b.dtype, b.device, b.requires_grad) for b in current)
        if metadata != self.buffer_metadata or any(
            a is not b for a, b in zip(current, self.buffers)
        ):
            return False
        try:
            return all(
                a.shape == b.shape
                and a.dtype == b.dtype
                and a.device == b.device
                and torch.equal(
                    a.detach().contiguous().reshape(-1).view(torch.uint8),
                    b.detach().contiguous().reshape(-1).view(torch.uint8),
                )
                for a, b in zip(current, local)
            )
        except RuntimeError:
            # Unusual buffer layouts retain ordinary capture invalidation.
            return False

    def _call(self, module, values):
        leaves = list(self.static)
        for slot, value in zip(self.tensor_slots, values):
            leaves[slot] = value
        args, kwargs = tree_unflatten(leaves, self.spec)
        return module(*args, **kwargs)

    def forward(self, values, rng_state=None):
        with self.lock, torch.no_grad():
            if self.pool_stack and self.capture_rank <= self.pool_stack[-1][0].capture_rank:
                self.generation += 1
                _COUNTS["shared_order_forward_fallback"] += 1
                return (
                    tuple(t.detach() for t in self.native_outputs(values)),
                    False,
                    self.generation,
                )
            _copy_inputs(self.inputs, values)
            if self.early_guards:
                self.forward_flags.arm()
            self.forward_graph.replay()
            self.generation += 1
            self.current = self.generation
            valid = self.forward_flag is None or (
                self.forward_flags.valid(self.forward_flag)
                if self.early_guards
                else bool(self.forward_flag)
            )
            if valid:
                if self.pool_stack is not None:
                    self.pool_stack.append((self, self.generation))
                    if len(self.pool_stack) > 1024:
                        del self.pool_stack[:-1024]
                _COUNTS["forward_replays"] += 1
                return tuple(t.clone() for t in self.outputs), True, self.generation
            _COUNTS["native_forward_fallback"] += 1
            with _rng_scope(rng_state, values[0].device):
                output = tuple(t.detach() for t in self.native_outputs(values))
            return output, False, self.generation

    def native_outputs(self, values, higher=False, parameters=None):
        module = self.local
        if parameters is not None:
            module = _clone(
                self.state.module,
                self.state.original,
                {id(p): v for p, v in zip(self.parameters, parameters)},
            )
        token = execution.MODE.set("math" if higher else "native")
        try:
            with self.state.controller.capture_context(), torch.enable_grad():
                result, _ = tree_flatten(self._call(module, values))
            return tuple(result[i] for i in self.output_slots)
        finally:
            execution.MODE.reset(token)

    def backward(self, values, upstream, generation, rng_state=None):
        with self.lock, torch.no_grad():
            if self.pool_stack is not None:
                frame = (self, generation)
                if not self.pool_stack or self.pool_stack[-1] != frame:
                    if frame in self.pool_stack:
                        self.pool_stack.remove(frame)
                    _COUNTS["shared_order_backward_fallback"] += 1
                    return None
                self.pool_stack.pop()
            if self.current != generation:
                _copy_inputs(self.inputs, values)
                with _rng_scope(rng_state, values[0].device):
                    if self.early_guards:
                        self.forward_flags.arm()
                    self.forward_graph.replay()
                self.current = generation
                if self.forward_flag is not None and not (
                    self.forward_flags.valid(self.forward_flag)
                    if self.early_guards
                    else bool(self.forward_flag)
                ):
                    return None
            _copy_inputs(self.upstream, tuple(upstream[i] for i in self.active_outputs))
            if self.early_guards:
                self.backward_flags.arm()
            self.backward_graph.replay()
            if self.backward_flag is not None and not (
                self.backward_flags.valid(self.backward_flag)
                if self.early_guards
                else bool(self.backward_flag)
            ):
                return None
            if self._pga_guard_graph is not None:
                self._pga_guard_graph.replay()
                if not bool(self._pga_guards_valid):
                    return None
            owned = self.packed.clone()
            _COUNTS["backward_replays"] += 1
            parts, offset = [], 0
            for item in self.gradient_layout:
                if item is None:
                    parts.append(None)
                else:
                    shape, size = item
                    parts.append(owned[offset : offset + size].view(shape))
                    offset += size
            return parts

    def eager_vjp(self, tensors, upstream, higher, rng_state=None):
        _COUNTS["native_backward_recomputes"] += 1
        if self.pool_stack is not None:
            self.pool_stack[:] = [frame for frame in self.pool_stack if frame[0] is not self]
        with torch.enable_grad(), _rng_scope(rng_state, tensors[0].device):
            views = tuple(t.view_as(t) if t.requires_grad else t for t in tensors)
            out = self.native_outputs(views[: self.input_count], higher, views[self.input_count :])
            active = [(a, b) for a, b in zip(out, upstream) if b is not None and a.requires_grad]
            targets = tuple(t for t in views if t.requires_grad)
            return torch.autograd.grad(
                [a for a, b in active],
                targets,
                [b for a, b in active],
                create_graph=higher,
                allow_unused=True,
            )


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, record, *tensors):
        ctx.set_materialize_grads(False)
        ctx.record = record
        ctx.save_for_backward(*tensors, *record.buffers)
        ctx.argument_count = len(tensors)
        ctx.rng_state = torch.cuda.get_rng_state(tensors[0].device) if record.stochastic else None
        out, ctx.valid, ctx.generation = record.forward(
            tensors[: record.input_count], ctx.rng_state
        )
        non_differentiable = [t for i, t in enumerate(out) if i not in record.active_outputs]
        if non_differentiable:
            ctx.mark_non_differentiable(*non_differentiable)
        return out

    @staticmethod
    def backward(ctx, *upstream):
        tensors, record = ctx.saved_tensors[: ctx.argument_count], ctx.record
        higher = torch.is_grad_enabled()
        values = None
        if (
            not higher
            and ctx.valid
            and all(upstream[i] is not None for i in record.active_outputs)
            and torch.cuda.current_stream(tensors[0].device).cuda_stream == record.stream
        ):
            values = record.backward(
                tensors[: record.input_count], upstream, ctx.generation, ctx.rng_state
            )
        if values is None:
            values = record.eager_vjp(tensors, upstream, higher, ctx.rng_state)
        iterator = iter(values)
        return (None,) + tuple(
            next(iterator) if needed else None for needed in ctx.needs_input_grad[1:]
        )


class _State:
    def __init__(self, controller, module):
        self.controller, self.module = controller, module
        self.original = module.forward
        self.previous = module.__dict__.get("forward")
        self.records = {}

    def eager(self, args, kwargs, tensors):
        native = execution.checkpointed(self.module) or (
            tensors and self.controller.native_stochastic_attention(tensors[0].device)
        )
        token = execution.MODE.set("native") if native else None
        try:
            return self.original(*args, **kwargs)
        finally:
            if token is not None:
                execution.MODE.reset(token)

    def call(self, args, kwargs):
        leaves, spec = tree_flatten((args, kwargs))
        tensors = [t for t in leaves if isinstance(t, torch.Tensor)]
        if not self.controller.eligible(self.module, tensors):
            return self.eager(args, kwargs, tensors)
        try:
            static = tuple(
                (i, _static(t)) for i, t in enumerate(leaves) if not isinstance(t, torch.Tensor)
            )
        except ValueError:
            return self.eager(args, kwargs, tensors)
        key = (
            str(spec),
            static,
            self.module.training,
            tuple((t.shape, t.stride(), t.dtype, t.device, t.requires_grad) for t in tensors),
            tuple((p.data_ptr(), p.requires_grad) for p in self.module.parameters()),
            tuple((b.data_ptr(), b._version) for b in self.module.buffers()),
            torch.cuda.current_stream(tensors[0].device).cuda_stream,
            threading.get_ident(),
        )
        with _CAPTURE_LOCK:
            record = self.records.get(key)
            if record is None:
                for previous, candidate in self.records.items():
                    # Buffer versions may change when loading an identical
                    # checkpoint. Check exact bytes only on that cache miss;
                    # the ordinary training path adds no GPU synchronization.
                    if (
                        previous[:5] == key[:5]
                        and previous[6:] == key[6:]
                        and tuple(p for p, _ in previous[5]) == tuple(p for p, _ in key[5])
                        and candidate.unchanged_buffers()
                    ):
                        record = candidate
                        break
                if record is not None:
                    self.records.clear()
                    self.records[key] = record
                    _COUNTS["unchanged_buffer_capture_reuses"] += 1
            if record is None:
                # Outstanding autograd tapes own their records independently.
                # Retaining an obsolete shape or pre-load_state_dict capture
                # here otherwise doubles private-pool memory after warmup.
                self.records.clear()
                plan = self.controller.plan(leaves, self.module)
                if not self.controller.fits(leaves, plan):
                    _COUNTS["memory_fallback"] += 1
                    self.controller.report(leaves, plan, captured=False)
                    return self.eager(args, kwargs, tensors)
                try:
                    record = _Record(self, leaves, spec, plan)
                except (
                    ValueError,
                    execution.CaptureDeclined,
                    torch.cuda.OutOfMemoryError,
                ) as error:
                    error.__traceback__ = None
                    return self.eager(args, kwargs, tensors)
                self.records[key] = record
                _COUNTS["captured_records"] += 1
                self.controller.report(
                    leaves, plan, captured=True, decisions=record.decisions, record=record
                )
        output = _Replay.apply(record, *tensors, *record.parameters)
        leaves = list(record.output_static)
        for slot, value in zip(record.output_slots, output):
            leaves[slot] = value
        return tree_unflatten(leaves, record.output_spec)


def forward(self, *args, **kwargs):
    state = _REGISTRY.get(self)
    if state is None:
        return type(self).forward(self, *args, **kwargs)
    return state.call(args, kwargs)


def _dispatch(original):
    @wraps(original)
    def wrapped(self, *args, **kwargs):
        return forward(self, *args, **kwargs)

    return wrapped


def _has_dropout(module):
    return any(
        m.training
        and (
            (isinstance(m, torch.nn.Dropout) and m.p > 0)
            or (type(m).__name__ == "GradeDropout" and m._dropout_prob > 0)
            or (isinstance(m, torch.nn.MultiheadAttention) and m.dropout > 0)
        )
        for m in module.modules()
    )


def _deterministic_parts(module):
    """Leave stochastic operations eager, select disjoint deterministic children."""
    if not _has_dropout(module) and type(module).forward is not torch.nn.Module.forward:
        if getattr(module.forward, "__func__", None) is type(module).forward and any(
            True for _ in module.parameters()
        ):
            return [module]
        return []
    return [part for child in module.children() for part in _deterministic_parts(child)]


class replay_modules:
    """Replay selected modules inside a context, with live weights and owned VJPs.

    ``capture_context`` optionally supplies a context manager that disables an
    application's caches while recording. It must preserve its arithmetic.
    CUDA compilation/capture and cache admission happen on the first valid call.
    Dropout is partitioned by default. ``stochastic_replay=True`` captures
    native CUDA dropout and owns the RNG state needed for tape recomputation.
    CPU randomness and explicit generators are unsupported. Autocast, hooks,
    checkpointed blocks and unqualified stacks use eager. ``early_guards=True``
    opts into completed guard decisions through mapped host memory when supported;
    output and gradient consumers remain ordered after the entire CUDA graph.
    """

    def __init__(
        self,
        modules,
        *,
        attention="auto",
        memory_budget_mb=49152,
        reserve_mb=8192,
        share_pool=True,
        verbose=True,
        partition_dropout=True,
        stochastic_replay=False,
        capture_context=nullcontext,
        early_guards=False,
    ):
        if attention not in ("auto", "native"):
            raise ValueError("attention must be auto or native")
        roots = tuple(modules)
        execution.register_checkpoint_roots(roots)
        self.has_dropout = any(_has_dropout(root) for root in roots)
        self.stochastic_replay = stochastic_replay
        self.early_guards = early_guards
        self.modules = tuple(
            part
            for root in roots
            for part in (
                _deterministic_parts(root)
                if partition_dropout
                and not stochastic_replay
                and _has_dropout(root)
                and not any(execution.checkpointed(m) for m in root.modules())
                else [root]
            )
        )
        self.attention_roots = sum(
            any(type(m).__name__ == "GeometricAttention" for m in root.modules())
            for root in self.modules
        )
        self.attention, self.capture_context = attention, capture_context
        self.memory_budget_mb, self.reserve_mb = memory_budget_mb, reserve_mb
        self.share_pool = share_pool
        self.verbose = verbose and os.environ.get("GATR_RUNTIME_LOG", "1") != "0"
        self._pools, self._pool_stacks, self._pool_ranks = {}, {}, {}
        if memory_budget_mb <= 0 or reserve_mb < 0:
            raise ValueError("Require a positive memory budget and nonnegative reserve")
        self.states = []

    def __enter__(self):
        if self.states or len({id(m) for m in self.modules}) != len(self.modules):
            raise ValueError("Replay contexts require distinct modules and a single active entry")
        descendants = [set(m.modules()) - {m} for m in self.modules]
        if any(other in children for children in descendants for other in self.modules):
            raise ValueError("Select disjoint replay modules, without their ancestors")
        for module in self.modules:
            if module in _REGISTRY:
                raise ValueError("Module already belongs to a replay context")
            if getattr(module.forward, "__func__", None) is not type(module).forward:
                raise ValueError("Replay requires the module's original class forward")
        for module in self.modules:
            state = _State(self, module)
            self.states.append(state)
            _REGISTRY[module] = state
            module.forward = MethodType(_dispatch(type(module).forward), module)
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        for state in self.states:
            _REGISTRY.pop(state.module, None)
            if state.previous is None:
                state.module.__dict__.pop("forward", None)
            else:
                state.module.forward = state.previous
            state.records.clear()
        self.states.clear()
        for stack in self._pool_stacks.values():
            stack.clear()
        self._pools.clear()
        self._pool_stacks.clear()
        self._pool_ranks.clear()

    def pool(self, device):
        if not self.share_pool:
            return None, None, 0
        key = (device, torch.cuda.current_stream(device).cuda_stream, threading.get_ident())
        if key not in self._pools:
            self._pools[key] = torch.cuda.graph_pool_handle()
            self._pool_stacks[key] = []
            self._pool_ranks[key] = 0
        rank = self._pool_ranks[key]
        self._pool_ranks[key] += 1
        return self._pools[key], self._pool_stacks[key], rank

    def eligible(self, module, tensors):
        if tensors and not fused_cuda.enabled("views", tensors[0].device):
            if any(
                type(m).__name__ in ("GeometricAttention", "GeometricBilinear")
                for m in module.modules()
            ):
                return False
        return (
            not torch.compiler.is_compiling()
            and torch.is_grad_enabled()
            and bool(tensors)
            and all(t.is_cuda and t.device == tensors[0].device and t.numel() for t in tensors)
            and all(t.dtype == torch.float32 for t in tensors if t.is_floating_point())
            and all(
                p.device == tensors[0].device and p.dtype == torch.float32
                for p in module.parameters()
            )
            and not any(b.requires_grad for b in module.buffers())
            and not any(
                isinstance(value, torch.Generator)
                for m in module.modules()
                for value in vars(m).values()
            )
            and (
                fused_cuda._supported(tensors[0].device)
                or fused_cuda._portable_cuda_supported(tensors[0].device)
            )
            and not torch.is_autocast_enabled("cuda")
            and not torch.cuda.is_current_stream_capturing()
            and not torch.are_deterministic_algorithms_enabled()
            and not torch._C._are_functorch_transforms_active()
            and torch.get_float32_matmul_precision() == "highest"
            and not torch.backends.cuda.matmul.allow_tf32
            and not any(
                getattr(torch.nn.modules.module, name, {})
                for name in (
                    "_global_forward_hooks",
                    "_global_forward_pre_hooks",
                    "_global_backward_hooks",
                    "_global_backward_pre_hooks",
                )
            )
            and not any(
                m._forward_hooks
                or m._forward_pre_hooks
                or m._backward_hooks
                or m._backward_pre_hooks
                or getattr(m, "_checkpoint_mlp", False)
                or getattr(m, "_checkpoint_attn", False)
                or execution.checkpointed(m)
                or (
                    isinstance(m, torch.nn.Dropout)
                    and m.p > 0
                    and m.training
                    and not self.stochastic_replay
                )
                or (
                    type(m).__name__ == "GradeDropout"
                    and m._dropout_prob > 0
                    and m.training
                    and not self.stochastic_replay
                )
                or isinstance(m, torch.nn.modules.batchnorm._BatchNorm)
                or type(m).__name__ in ("SparseGeoMoE", "BranchedGeoMoE")
                for m in module.modules()
            )
        )

    def plan(self, leaves, module=None):
        from gatr.primitives import _compensated_attention as attention

        masks = [t for t in leaves if type(t) is BlockDiagonalMask]
        pairs, minimum = 0, 0
        if masks:
            qs, ks = masks[0].q_seqinfo.seqstart_py, masks[0].k_seqinfo.seqstart_py
            regions = [(b - a, d - c) for a, b, c, d in zip(qs, qs[1:], ks, ks[1:])]
            pairs = sum(q * k for q, k in regions)
            minimum = min(min(q, k) for q, k in regions)
        mode = self.attention
        cached = mode == "auto" and attention._CACHE_ENABLED and attention._QUERY_BLOCK == 0
        reason = (
            "caller-selected native arithmetic"
            if mode == "native"
            else "guarded attention; cache admission"
        )
        has_attention = module is None or any(
            type(m).__name__ == "GeometricAttention" for m in module.modules()
        )
        head_widths = (
            []
            if module is None
            else [
                16 * m.log_weights.shape[-1]
                for m in module.modules()
                if type(m).__name__ == "GeometricAttention"
            ]
        )
        if not has_attention:
            mode, cached, reason = "native", False, "deterministic algebra/projection replay"
        elif self.native_stochastic_attention(
            next(t.device for t in leaves if isinstance(t, torch.Tensor))
        ):
            # Whole stochastic tapes have a separate long-update qualification.
            # Retain native attention for partitioned replay and short regions.
            # Whole tapes may use the qualified centered cache at width128 or
            # native forward plus the guarded full three-product VJP at256.
            if (
                self.stochastic_replay
                and cached
                and masks
                and minimum >= attention._MIN_TOKENS
                and head_widths
                and all(width == 128 for width in head_widths)
                and 16 * pairs * self.attention_roots <= self.cache_budget(leaves)
            ):
                reason = "whole stochastic replay: guarded centered cache fits memory budget"
            elif (
                self.stochastic_replay
                and masks
                and minimum >= attention._MIN_TOKENS
                and head_widths
                and all(width == 256 for width in head_widths)
            ):
                mode, cached, reason = (
                    "native_vjp",
                    False,
                    "whole stochastic replay: native forward with guarded three-product backward",
                )
            else:
                mode, cached, reason = (
                    "native",
                    False,
                    "stochastic training: native attention preserves qualified gradient tolerance",
                )
        elif mode == "auto" and masks and minimum < attention._MIN_TOKENS:
            mode, cached, reason = "native", False, "short regions: replay native attention"
        elif mode == "auto" and head_widths and any(width != 128 for width in head_widths):
            mode, cached, reason = (
                "native_vjp",
                False,
                "native forward avoids persistent probability tapes at this feature width",
            )
        elif cached and 16 * pairs * self.attention_roots > self.cache_budget(leaves):
            mode, cached, reason = (
                "native_vjp",
                False,
                "projected probability tapes exceed half the memory budget",
            )
        return dict(attention=mode, cache=cached, pairs=pairs, reason=reason)

    def native_stochastic_attention(self, device):
        return (
            self.has_dropout
            and self.attention == "auto"
            and device.type == "cuda"
            and torch.cuda.get_device_capability(device) != (7, 5)
        )

    def cache_budget(self, leaves):
        device = next(t.device for t in leaves if isinstance(t, torch.Tensor))
        capacity = min(
            self.memory_budget_mb * 1024**2, torch.cuda.get_device_properties(device).total_memory
        )
        return (
            max(0, capacity - self.reserve_mb * 1024**2 - torch.cuda.memory_allocated(device)) / 2
        )

    def report(self, leaves, plan, captured, decisions=(), record=None):
        if not self.verbose:
            return
        tensors = [t for t in leaves if isinstance(t, torch.Tensor)]
        pga_backward = (
            "native_order_sparse"
            if getattr(record, "_native_order_pga", False)
            else "guarded_sparse_with_native_fallback"
            if getattr(record, "_pga_guard_graph", None) is not None
            else "native"
        )
        pga_forward = (
            "bounded_sparse_with_native_fallback"
            if getattr(record, "_bounded_pga_forward", False)
            else "native_order_sparse"
            if getattr(record, "_native_order_forward", False)
            else "native"
        )
        early_guards = tuple(
            getattr(getattr(record, name + "_flags"), "reason", "disabled")
            if record is not None
            else "not captured"
            for name in ("forward", "backward")
        )
        key = (
            tensors[0].device,
            tuple((t.shape, t.dtype) for t in tensors),
            plan["attention"],
            plan["cache"],
            captured,
            self.stochastic_replay,
            pga_backward,
            pga_forward,
            early_guards,
        )
        if key in _LOGGED:
            return
        _LOGGED.add(key)
        properties = torch.cuda.get_device_properties(tensors[0].device)
        free, _ = torch.cuda.mem_get_info(tensors[0].device)
        print(
            "GATr runtime "
            + json.dumps(
                dict(
                    capability=[properties.major, properties.minor],
                    multiprocessors=properties.multi_processor_count,
                    total_vram_gib=round(properties.total_memory / 1024**3, 2),
                    free_vram_gib=round(free / 1024**3, 2),
                    budget_mib=self.memory_budget_mb,
                    early_guards=dict(zip(("forward", "backward"), early_guards)),
                    attention=plan["attention"],
                    actual_attention=decisions,
                    pga_forward=pga_forward,
                    pga_backward=pga_backward,
                    probability_cache=plan["cache"],
                    graph_pool="shared" if self.share_pool else "private",
                    stochastic_replay=self.stochastic_replay,
                    captured=captured,
                    input_shapes=[list(t.shape) for t in tensors],
                    reason=plan["reason"] if captured else "capture memory admission declined",
                )
            ),
            file=sys.stderr,
            flush=True,
        )

    def fits(self, leaves, plan=None):
        tensors = [t for t in leaves if isinstance(t, torch.Tensor)]
        free, _ = torch.cuda.mem_get_info(tensors[0].device)
        estimate = 80 * sum(t.numel() for t in tensors)
        plan = self.plan(leaves) if plan is None else plan
        if plan["cache"]:
            estimate += 48 * plan["pairs"]
        elif plan["attention"] == "native_vjp":
            estimate += 32 * plan["pairs"]
        return (
            free - estimate >= self.reserve_mb * 1024**2
            and torch.cuda.memory_reserved(tensors[0].device) + estimate
            <= self.memory_budget_mb * 1024**2
        )
