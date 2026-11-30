"""Private execution context for captured geometric attention.

Every deferred guard still runs on the GPU. Its owning record reads the reduced
decision after replay and discards unsafe results before returning them.
"""
from contextvars import ContextVar
from functools import lru_cache
from weakref import WeakKeyDictionary, WeakSet

MODE = ContextVar("gatr_attention_graph_mode", default=None)
FLAGS = ContextVar("gatr_attention_graph_flags", default=None)
BACKWARD_FLAGS = ContextVar("gatr_attention_graph_backward_flags", default=None)
CACHE_PLAN = ContextVar("gatr_attention_graph_cache", default=None)
CHOICES = ContextVar("gatr_attention_graph_choices", default=None)
_CHECKPOINT_PARENTS = WeakKeyDictionary()


def _own_checkpoint(module):
    return getattr(module, "_checkpoint_mlp", False) or getattr(module, "_checkpoint_attn", False)


def register_checkpoint_roots(roots):
    # Keep weak parent links after context close: an outstanding checkpoint
    # can recompute later and must see the same tensor-saving implementation.
    for root in roots:
        for parent in root.modules():
            if _own_checkpoint(parent):
                for child in parent.modules():
                    _CHECKPOINT_PARENTS.setdefault(child, WeakSet()).add(parent)


def checkpointed(module):
    return _own_checkpoint(module) or any(
        _own_checkpoint(parent) for parent in _CHECKPOINT_PARENTS.get(module, ())
    )


def record_choice(name, q, v, cached=False):
    active = CHOICES.get()
    if active is not None:
        active.append(
            dict(
                strategy=name,
                qk_features=q.shape[-1],
                value_features=v.shape[-1],
                query_tokens=q.shape[-2],
                kv_tokens=v.shape[-2],
                probability_cache=cached,
            )
        )


def checked(flags):
    active = FLAGS.get()
    if active is None:
        return bool(flags if flags.ndim == 0 else flags.all())
    active.append(flags.reshape(-1))
    return True


def dispatch(q, k, v, mask, scale):
    """Intercept only the private record's call; ordinary calls return None."""
    mode = MODE.get()
    if mode is None:
        return None
    from gatr.primitives import _compensated_attention as attention
    from gatr.primitives._attention_layout import native_inputs

    if mode == "native_vjp":
        starts = attention._layout(q, k, v, mask)
        if (
            starts is not None
            and q.shape[1] == 4
            and (q.shape[-1], v.shape[-1]) in ((64, 80), (128, 160), (256, 320))
            and attention._supported(q.device)
            and attention._WORD_ONLY
            and attention._RANGE_POLICY == "signal_budget"
            and all(
                min(b - a, d - c) >= attention._MIN_TOKENS
                for a, b, c, d in zip(starts[0], starts[0][1:], starts[1], starts[1][1:])
            )
        ):
            return _native_vjp_class().apply(q, k, v, mask, scale, starts)
        mode = "native"

    if mode == "centered_auto":
        starts = attention._layout(q, k, v, mask)
        # Native FP32 forward plus the guarded high/low VJP has lower
        # persistent storage and covers widths outside the centered family.
        native_vjp = (
            starts is not None
            and q.shape[1] == 4
            and (q.shape[-1], v.shape[-1]) in ((64, 80), (256, 320))
            and attention._supported(q.device)
            and attention._WORD_ONLY
            and attention._RANGE_POLICY == "signal_budget"
            and all(
                min(b - a, d - c) >= attention._MIN_TOKENS
                for a, b, c, d in zip(starts[0], starts[0][1:], starts[1], starts[1][1:])
            )
        )
        if native_vjp:
            return _native_vjp_class().apply(q, k, v, mask, scale, starts)
        supported = (
            starts is not None
            and q.shape[1] == 4
            and q.shape[-1] in (64, 128)
            and attention._supported(q.device)
            and attention._WORD_ONLY
            and attention._RANGE_POLICY == "signal_budget"
            and attention._CENTERED_FORWARD
            and attention._FORWARD_POLICY in ("cached", "streaming")
            and all(
                min(b - a, d - c) >= attention._MIN_TOKENS
                for a, b, c, d in zip(starts[0], starts[0][1:], starts[1], starts[1][1:])
            )
        )
        mode = "centered" if supported else "native"

    if mode == "native":
        record_choice("native", q, v)
        from gatr.primitives.attention import FORCE_XFORMERS, torch_sdpa
        from xformers.ops import AttentionBias, memory_efficient_attention

        if FORCE_XFORMERS or isinstance(mask, AttentionBias):
            return memory_efficient_attention(
                *native_inputs(q, k, v), attn_bias=mask, scale=scale
            ).transpose(1, 2)
        return torch_sdpa(q, k, v, attn_mask=mask, scale=scale)
    starts = attention._layout(q, k, v, mask)
    if starts is None:
        raise CaptureDeclined("Unsupported captured attention layout")
    if mode == "math":
        return attention._reference(q, k, v, starts, scale)
    return _centered_function().apply(q, k, v, mask, scale, starts)


class CaptureDeclined(RuntimeError):
    """A record cannot safely capture this configuration."""


@lru_cache(None)
def _native_vjp_class():
    from gatr.primitives import _compensated_attention as attention

    class CapturedNativeVJP(attention._Compensated):
        @staticmethod
        def forward(ctx, q, k, v, mask, scale, starts):
            ctx.graph_backward_flags = BACKWARD_FLAGS.get()
            attention._COUNTS["captured_native_vjp_forward"] += 1
            record_choice("native_forward_guarded_vjp", q, v)
            return attention._Compensated.forward(ctx, q, k, v, mask, scale, starts)

        @staticmethod
        def backward(ctx, g):
            token = FLAGS.set(ctx.graph_backward_flags)
            try:
                return attention._Compensated.backward(ctx, g)
            finally:
                FLAGS.reset(token)

    return CapturedNativeVJP


def _centered_function():
    # Lazy creation avoids importing optional attention kernels for CPU use.
    return _function_class()


@lru_cache(None)
def _function_class():
    from gatr.primitives._guarded_attention_forward import GuardedForward
    from gatr.primitives._centered_attention_forward import forward

    class CapturedCentered(GuardedForward):
        @staticmethod
        def forward(ctx, q, k, v, mask, scale, starts):
            ctx.graph_backward_flags = BACKWARD_FLAGS.get()
            out = forward(ctx, q, k, v, mask, scale, starts)
            if out is None:
                raise CaptureDeclined("Centered geometric attention declined capture")
            record_choice("centered_" + ctx.strategy, q, v, ctx.strategy == "cached")
            return out

        @staticmethod
        def backward(ctx, g):
            # CUDA autograd may execute Python backward on another thread.
            token = FLAGS.set(ctx.graph_backward_flags)
            try:
                return GuardedForward.backward(ctx, g)
            finally:
                FLAGS.reset(token)

    return CapturedCentered
