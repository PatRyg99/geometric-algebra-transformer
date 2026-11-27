"""Near-tie attention trajectories: outputs, VJPs, parameters and Adam states.

Small direct Q/K/V parameters deliberately test cancellation and optimizer
sensitivity. Native/native controls use the same data, update order and loss.
Run in addition to the full-length profiler and the ordinary finite-edge gate.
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


def initial(n, w, case, factor, orthogonal_variation=False, low_score_outliers=0):
    d = 10 * w
    useful = 8 * w
    q = torch.zeros(1, 4, n, d, device="cuda")
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    random_case = case in ("random", "offset_random", "cancelled_random")
    if random_case:
        generator = torch.Generator(device="cuda").manual_seed(781 + n + w)
        shape = (1, 4, n, useful)
        q[..., :useful] = torch.randn(shape, device="cuda", generator=generator) * factor
        k[..., :useful] = torch.randn(shape, device="cuda", generator=generator) * factor
        if case == "offset_random":
            q[..., :useful] += 3.7 * factor
            k[..., :useful] += 3.7 * factor
        if case == "cancelled_random":
            q[..., :useful] = 3.7 * factor
            k[..., :useful] = 3.7 * factor
            k[..., 1:useful:2].neg_()
            k[..., :useful] += torch.randn(shape, device="cuda", generator=generator) * (
                0.1 * factor
            )
    elif case == "rare_top":
        q[..., 0] = useful**0.5 * factor
        k[..., 0] = torch.linspace(-1.0, 1.0, n, device="cuda") * factor
        high = 14.0 * factor / (useful / d) ** 0.5
        k[:, :, 1, 0] = high
        k[:, :, 3, 0] = torch.nextafter(torch.tensor(high), torch.tensor(float("inf"))).item()
    elif case == "concentrated":
        q[..., 0] = 52.01585006713867 * factor
        k[:, :, : n // 2, 0] = 33.671871185302734 * factor
        k[:, :, n // 2 :, 0] = 33.671875 * factor
    else:
        q[..., :useful] = 3.801573 * factor
        first = 3.745932 * factor
        second = torch.nextafter(torch.tensor(first), torch.tensor(float("inf"))).item()
        k[:, :, : n // 2, :useful] = first
        k[:, :, n // 2 :, :useful] = second
        if case == "cancellation":
            k[..., ::2].neg_()
    if orthogonal_variation:
        # Variation in a direction initially orthogonal to every query must
        # not conceal optimizer-sensitive near-tied logits from a guard.
        q[..., useful - 1] = 0.0
        k[..., useful - 1] = torch.linspace(-40.0 * factor, 40.0 * factor, n, device="cuda")
    if low_score_outliers:
        k[:, :, :low_score_outliers, :useful].neg_()
    v[:, :, : n // 2, :] = 4.0
    v[:, :, n // 2 :, :] = -3.0
    if random_case:
        v.copy_(torch.randn(v.shape, device="cuda", generator=generator))
    if case == "rare_top":
        v[:, :, 1, :] = 4.0
        v[:, :, 3, :] = -3.0
    return q, k, v


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", default="compensated_backward-select")
    p.add_argument("--candidate-features", default="")
    p.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--tokens", type=int, default=17)
    p.add_argument("--learning-rates", type=float, nargs="+", default=[1e-4, 1e-3])
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--orthogonal-key-variation", action="store_true")
    p.add_argument("--low-score-outliers", type=int, default=0)
    p.add_argument(
        "--cases",
        nargs="+",
        choices=(
            "concentrated",
            "coherent",
            "cancellation",
            "random",
            "offset_random",
            "cancelled_random",
            "rare_top",
        ),
        default=["concentrated", "coherent", "cancellation"],
    )
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    profile._CANDIDATE_FEATURES = frozenset(filter(None, a.candidate_features.split(",")))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    cap = torch.cuda.get_device_capability()
    environment = dict(
        argv=sys.argv,
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        capability=cap,
        atol=1e-5,
        rtol=1.3e-6,
        tf32=False,
        orthogonal_key_variation=a.orthogonal_key_variation,
        compensated_word_only=comp._WORD_ONLY,
        compensated_forward_active=comp._FORWARD,
        compensated_adjoint_rms_sq_limit=comp._ADJOINT_RMS_SQ_LIMIT,
        source_snapshot=snapshot_sources(ROOT, a.out / "source-snapshots"),
    )
    from gatr.primitives import _attention_distribution_guard as distribution_policy

    environment["max_dot_bound"] = distribution_policy._MAX_DOT_BOUND
    environment["minimum_probability_std_ratio"] = distribution_policy._MIN_PROB_STD_RATIO
    (a.out / "environment.json").write_text(json.dumps(environment, indent=2) + "\n")
    if a.backend.startswith("triton") and cap not in ((8, 0), (8, 6)):
        (a.out / "summary.json").write_text(
            json.dumps(
                dict(status="unsupported", reason="SM80/SM86 streaming runtime is unavailable")
            )
            + "\n"
        )
        return
    comp._MIN_TOKENS = 1
    mask = BlockDiagonalMask.from_seqlens([a.tokens], device="cuda")
    rows = []
    for w in a.widths:
        for case in a.cases:
            for factor in (0.25, 1.0):
                for nonlinear in (False, True):
                    for lr in a.learning_rates:
                        seed = initial(
                            a.tokens,
                            w,
                            case,
                            factor,
                            a.orthogonal_key_variation,
                            a.low_score_outliers,
                        )
                        before_dispatch = profile.dispatch_counts()
                        params = [[torch.nn.Parameter(t.clone()) for t in seed] for _ in range(3)]
                        opts = [torch.optim.Adam(values, lr=lr, eps=1e-7) for values in params]
                        checks = []
                        controls = []
                        error = None
                        try:
                            for step in range(a.steps + 1):
                                snapshots = []
                                for side in range(3):
                                    opts[side].zero_grad(set_to_none=True)
                                    with profile.backend(a.backend if side == 1 else "xformers"):
                                        out = profile.operation(params[side], mask, "core")[0]
                                        ((out.sin() if nonlinear else out).sum() * 1e-6).backward()
                                    snapshots.append(
                                        [
                                            out.detach().cpu(),
                                            *[v.grad.detach().cpu() for v in params[side]],
                                        ]
                                    )
                                for side, destination in ((1, checks), (2, controls)):
                                    destination.extend(
                                        dict(
                                            step=step,
                                            phase="output_or_vjp",
                                            tensor=i,
                                            **profile.comparison(u, v)
                                        )
                                        for i, (u, v) in enumerate(
                                            zip(snapshots[0], snapshots[side])
                                        )
                                    )
                                if step == a.steps:
                                    break
                                for opt in opts:
                                    opt.step()
                                for side, destination in ((1, checks), (2, controls)):
                                    for i, (ref, value) in enumerate(zip(params[0], params[side])):
                                        destination.append(
                                            dict(
                                                step=step,
                                                phase="parameter",
                                                tensor=i,
                                                **profile.comparison(ref, value)
                                            )
                                        )
                                        for key in opts[0].state[ref]:
                                            destination.append(
                                                dict(
                                                    step=step,
                                                    phase="adam_" + key,
                                                    tensor=i,
                                                    **profile.comparison(
                                                        opts[0].state[ref][key],
                                                        opts[side].state[value][key],
                                                    )
                                                )
                                            )
                            passed = all(c["passed"] for c in checks)
                            native_ok = all(c["passed"] for c in controls)
                        except Exception as caught:
                            passed = False
                            native_ok = False
                            error = repr(caught)
                        paths = profile.dispatch_difference(
                            before_dispatch, profile.dispatch_counts()
                        )
                        if (
                            case == "random"
                            and factor == 1.0
                            and a.backend in ("compensated_backward-select",)
                        ):
                            fast = paths.get("compensated.compensated_backward", 0)
                            if not fast:
                                passed = False
                                error = (
                                    "The nondegenerate random case did not exercise fast backward"
                                )
                        row = dict(
                            tokens=a.tokens,
                            width=w,
                            scalars=4 * w,
                            backend=a.backend,
                            case=case,
                            factor=factor,
                            nonlinear=nonlinear,
                            learning_rate=lr,
                            steps=a.steps,
                            orthogonal_key_variation=a.orthogonal_key_variation,
                            low_score_outliers=a.low_score_outliers,
                            dispatch=paths,
                            native_native_passed=native_ok,
                            precision=checks,
                            native_control=controls,
                            precision_passed=passed,
                            status="passed" if passed and native_ok else "rejected",
                        )
                        if error:
                            row["error"] = error
                        rows.append(row)
                        (a.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
                        print(
                            json.dumps(
                                {
                                    k: v
                                    for k, v in row.items()
                                    if k not in ("precision", "native_control")
                                }
                            ),
                            flush=True,
                        )
    summary = dict(
        cases=len(rows),
        passed=sum(r["status"] == "passed" for r in rows),
        rejected=sum(r["status"] != "passed" for r in rows),
        native_control_failures=sum(not r["native_native_passed"] for r in rows),
    )
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    if summary["rejected"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
