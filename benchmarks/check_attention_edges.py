"""Finite near-tie attention checks for the GPU under test, including Ampere.

Run this before accepting a hardware-specific profiler result. The ordinary
profiler supplies the full length/width matrix, nonfinite and ragged checks.
Here small edge cases deliberately lower the compensated minimum-token guard
to exercise its arithmetic. Unsupported hardware is recorded without a gain.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks")]
import profile_attention_5k as profile
import torch
from source_manifest import snapshot_sources
from xformers.ops.fmha.attn_bias import BlockDiagonalMask

from gatr.primitives import _compensated_attention as comp


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", default="compensated_backward-select")
    p.add_argument("--candidate-features", default="")
    p.add_argument("--tokens", type=int, nargs="+", default=[17])
    p.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    profile._CANDIDATE_FEATURES = frozenset(filter(None, a.candidate_features.split(",")))
    cap = torch.cuda.get_device_capability()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    environment = dict(
        argv=sys.argv,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        capability=cap,
        atol=1e-5,
        rtol=1.3e-6,
        tf32=False,
        compensated_adjoint_rms_sq_limit=comp._ADJOINT_RMS_SQ_LIMIT,
        compensated_forward_active=comp._FORWARD,
        source_snapshot=snapshot_sources(ROOT, a.out / "source-snapshots"),
    )
    from gatr.primitives import _attention_distribution_guard as distribution_policy

    environment.update(
        max_dot_bound=distribution_policy._MAX_DOT_BOUND,
        minimum_probability_std_ratio=distribution_policy._MIN_PROB_STD_RATIO,
    )
    (a.out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    if a.backend.startswith("triton") and cap not in ((8, 0), (8, 6)):
        result = dict(
            status="unsupported",
            reason="Streaming prototype requires SM80/SM86; no execution or speedup claimed",
        )
        (a.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(result))
        return
    comp._MIN_TOKENS = 1
    rows = []
    for n in a.tokens:
        for w in a.widths:
            d = 10 * w
            useful = 8 * w
            for case in ("concentrated", "coherent", "cancellation"):
                for factor in (0.25, 1.0):
                    q = torch.zeros(1, 4, n, d, device="cuda")
                    k = torch.zeros_like(q)
                    v = torch.zeros_like(q)
                    if case == "concentrated":
                        q[..., 0] = 52.01585006713867 * factor
                        k[:, :, : n // 2, 0] = 33.671871185302734 * factor
                        k[:, :, n // 2 :, 0] = 33.671875 * factor
                    else:
                        q[..., :useful] = 3.801573 * factor
                        first = 3.745932 * factor
                        second = torch.nextafter(
                            torch.tensor(first), torch.tensor(float("inf"))
                        ).item()
                        k[:, :, : n // 2, :useful] = first
                        k[:, :, n // 2 :, :useful] = second
                        if case == "cancellation":
                            k[..., ::2].neg_()
                    v[:, :, : n // 2, :] = 4.0
                    v[:, :, n // 2 :, :] = -3.0
                    xs = [t.requires_grad_() for t in (q, k, v)]
                    mask = BlockDiagonalMask.from_seqlens([n], device="cuda")

                    def evaluate(name, nonlinear, scale):
                        with profile.backend(name):
                            out = profile.operation(xs, mask, "core")[0]
                            g = torch.autograd.grad(
                                out.sin().sum() * scale if nonlinear else out,
                                xs,
                                None if nonlinear else torch.full_like(out, scale),
                            )
                        return [t.detach().cpu() for t in (out, *g)]

                    for nonlinear in (False, True):
                        for scale in (1.0, 1e-6):
                            native = evaluate("xformers", nonlinear, scale)
                            control = evaluate("xformers", nonlinear, scale)
                            controls = [profile.comparison(u, v) for u, v in zip(native, control)]
                            try:
                                observed = evaluate(a.backend, nonlinear, scale)
                                checks = [
                                    profile.comparison(u, v) for u, v in zip(native, observed)
                                ]
                                row = dict(
                                    tokens=n,
                                    width=w,
                                    scalars=4 * w,
                                    backend=a.backend,
                                    case=case,
                                    factor=factor,
                                    nonlinear=nonlinear,
                                    adjoint_scale=scale,
                                    native_control=controls,
                                    native_native_passed=all(c["passed"] for c in controls),
                                    precision=checks,
                                    precision_passed=all(c["passed"] for c in checks),
                                    status="passed"
                                    if all(c["passed"] for c in checks)
                                    else "rejected",
                                )
                            except Exception as error:
                                row = dict(
                                    tokens=n,
                                    width=w,
                                    backend=a.backend,
                                    status="failed",
                                    error=repr(error),
                                )
                            rows.append(row)
                            (a.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
                    del xs, q, k, v
    summary = dict(
        cases=len(rows),
        passed=sum(r["status"] == "passed" and r["native_native_passed"] for r in rows),
        rejected=sum(r["status"] != "passed" for r in rows),
        native_control_failures=sum(r.get("native_native_passed") is False for r in rows),
    )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    if summary["rejected"] or summary["native_control_failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
