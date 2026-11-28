"""Observe real attention ranges after timing; never weaken runtime guards."""
import json
import sys
from pathlib import Path

import torch


def observe(module, operation, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    classes = [module._Compensated]
    guarded = sys.modules.get("gatr.primitives._guarded_attention_forward")
    if guarded is not None:
        classes.append(guarded.GuardedForward)
    originals = {cls: cls.backward for cls in classes}
    rows = []
    saved = set()

    def instrumented(ctx, gradient, original):
        saved_tensors = ctx.saved_tensors
        q, k, v = saved_tensors[:3]
        output = saved_tensors[3] if hasattr(ctx, "strategy") else saved_tensors[6]
        norms = [t.detach().square().mean(-1).amax().item() for t in (q, k, v, gradient)]
        qnorm = q.detach().square().mean(-1).amax(-1)
        knorm = k.detach().square().mean(-1).amax(-1)
        bound = ((qnorm * knorm).sqrt() * q.shape[-1] * abs(ctx.scale)).amax().item()
        reasons = []
        if max(norms[:3]) > 16:
            reasons.append("values")
        if norms[3] > module._ADJOINT_RMS_SQ_LIMIT:
            reasons.append("adjoint")
        if bound > 32:
            reasons.append("dot_bound")
        row = dict(
            backward_index=len(rows),
            forward_strategy=getattr(ctx, "strategy", "native"),
            range_policy=module._RANGE_POLICY,
            q_shape=list(q.shape),
            v_shape=list(v.shape),
            row_rms_squared_max=norms,
            cauchy_dot_bound=bound,
            range_reasons=reasons,
        )
        rows.append(row)
        key = tuple(reasons)
        if key not in saved:
            saved.add(key)

            def host(t):
                # Preserve shared-head views without writing four identical copies.
                if t.ndim == 4 and t.shape[1] > 1 and t.stride(1) == 0:
                    return dict(tensor=t[:, :1].detach().cpu(), expand_heads=t.shape[1])
                return dict(tensor=t.detach().cpu(), expand_heads=None)

            archive = destination / ("case-" + str(len(rows) - 1) + ".pt")
            torch.save(
                dict(
                    q=host(q),
                    k=host(k),
                    v=host(v),
                    g=host(gradient),
                    out=host(output.transpose(1, 2)),
                    starts=ctx.starts,
                    scale=ctx.scale,
                    needs=ctx.needs_input_grad[:3],
                ),
                archive,
            )
            row["archive"] = str(archive.resolve())
        return original(ctx, gradient)

    def wrapper(original):
        def wrapped(ctx, gradient):
            return instrumented(ctx, gradient, original)

        return wrapped

    for cls, original in originals.items():
        cls.backward = staticmethod(wrapper(original))
    try:
        operation()
    finally:
        for cls, original in originals.items():
            cls.backward = staticmethod(original)
    output = destination / "ranges.json"
    output.write_text(json.dumps(rows, indent=2) + "\n")
    return dict(path=str(output.resolve()), records=len(rows), unique_range_cases=len(saved))
