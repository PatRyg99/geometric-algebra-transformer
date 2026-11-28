"""Read-only AB-GATr / AB-UPT training comparison with GATr precision gates.

AB-UPT is an architecture comparator, not a numerically equivalent model.
Its existing anchor-only core is called directly because its application wrapper
reshapes empty queries with an ambiguous -1 dimension. No application is edited.
"""
import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "benchmarks"), str(ROOT.parent), str(ROOT.parent / "src")]
import torch
from profile_abgatr_5k import fixture, snapshot, step, tensors
from profile_attention_5k import backend, comparison, dispatch_counts, dispatch_difference, interval

from gatr.utils import fused_cuda


def cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu(v) for k, v in value.items()}
    return value


def optimizer_state(model, opt):
    return {name: cpu(opt.state[p]) for name, p in model.named_parameters()}


class AnchorOnlyUPT(torch.nn.Module):
    def __init__(self, core):
        super().__init__()
        self.core = core

    def forward(self, data):
        from src.vascul_aid.utils.concat_channels import concat_channels
        from torch_geometric.data import Data

        geometry = concat_channels(Data(**data["geometry"]), True, wavelength=1000)
        volume = concat_channels(Data(**data["domain"]), True, wavelength=1000)
        sa, sq, va, vq = self.core(
            geometry_position=geometry.x,
            geometry_supernode_idx=geometry.anchors_index,
            geometry_batch_idx=None,
            surface_anchor_position=geometry.x[geometry.anchors_index][None],
            volume_anchor_position=volume.x[volume.anchors_index][None],
            surface_query_position=None,
            volume_query_position=None,
        )
        result = []
        for t in (va, vq, sa, sq):
            t = t.reshape(t.shape[0], 1, 4)
            result.extend((t[..., :3], t[..., 3:]))
        return tuple(result)


def timed(model, data, opt, name=None):
    before = dispatch_counts()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter_ns()
    if name is not None:
        events = step(model, data, opt, name)
    else:
        opt.zero_grad(set_to_none=True)
        events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        events[0].record()
        out = model(data)
        events[1].record()
        (out[0].square().mean() + out[4].square().mean()).backward()
        events[2].record()
        opt.step()
        events[3].record()
    torch.cuda.synchronize()
    return dict(
        wall_ms=(time.perf_counter_ns() - start) / 1e6,
        forward_ms=events[0].elapsed_time(events[1]),
        backward_ms=events[1].elapsed_time(events[2]),
        optimizer_ms=events[2].elapsed_time(events[3]),
        peak_bytes=torch.cuda.max_memory_allocated(),
        reserved_bytes=torch.cuda.memory_reserved(),
        dispatch=dispatch_difference(before, dispatch_counts()),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--application-root", type=Path, default=ROOT.parent)
    p.add_argument("--tokens", type=int, nargs="+", default=[500, 1000, 2000, 5000, 10000])
    p.add_argument("--widths", type=int, nargs="+", default=[8, 16, 32])
    p.add_argument("--upt", choices=("config", "features"), default="config")
    p.add_argument("--repeats", type=int, default=13)
    p.add_argument("--backend", default="compensated_backward-select")
    p.add_argument("--candidate-features", default="attention_strides,pack_shared_heads")
    p.add_argument("--checkpoint-blocks", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    sys.path[:0] = [str(a.application_root), str(a.application_root / "src")]
    import profile_attention_5k as profile
    from src.vascul_aid.models.architectures.abgatr import ABGATr
    from src.vascul_aid.models.nn.abupt.model import AnchoredBranchedUPT

    profile._CANDIDATE_FEATURES = frozenset(filter(None, a.candidate_features.split(",")))
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    fused_cuda._REQUESTED = frozenset(("attention", "routing", "norm", "norm_fused", "views"))
    from source_manifest import snapshot_sources

    from gatr.primitives import _attention_distribution_guard as distribution_policy
    from gatr.primitives import _compensated_attention as comp_policy

    (a.out / "environment.json").write_text(
        json.dumps(
            dict(
                argv=sys.argv,
                torch=torch.__version__,
                gpu=torch.cuda.get_device_name(),
                tf32=False,
                atol=1e-5,
                rtol=1.3e-6,
                max_dot_bound=distribution_policy._MAX_DOT_BOUND,
                minimum_probability_std_ratio=distribution_policy._MIN_PROB_STD_RATIO,
                compensated_adjoint_rms_sq_limit=comp_policy._ADJOINT_RMS_SQ_LIMIT,
                compensated_forward_active=comp_policy._FORWARD,
                source_snapshot=snapshot_sources(ROOT, a.out.parent / "source-snapshots"),
            ),
            indent=2,
        )
        + "\n"
    )
    rows = []
    for n in a.tokens:
        for w in a.widths:
            row = dict(
                tokens=n,
                width=w,
                scalars=4 * w,
                upt=a.upt,
                backend=a.backend,
                candidate_features=a.candidate_features,
                checkpoint_blocks=a.checkpoint_blocks,
                extra_queries=0,
            )
            objects = []
            try:
                torch.manual_seed(6017 + w)
                data = fixture(n, torch.device("cuda"), 0)
                kwargs = dict(
                    d_model=w,
                    num_attn_heads=4,
                    blocks="scscscscs",
                    num_boundary_blocks=2,
                    num_domain_blocks=2,
                    dropout_probability=0.0,
                    pooling_mode="message_passing",
                    runtime_optimizations=True,
                    runtime_cuda_graphs=False,
                    checkpoint=["mlp", "attention"] if a.checkpoint_blocks else None,
                )
                reference = ABGATr(2, 2, 2, 3, **kwargs).cuda().train()
                weights = cpu(reference.state_dict())
                initial = snapshot(reference, data, "xformers")
                opt = torch.optim.Adam(reference.parameters(), lr=1e-5, eps=1e-7)
                # Same updates as the candidate will receive, outside comparison timing.
                for _ in range(a.repeats + 3):
                    step(reference, data, opt, "xformers")
                expected = snapshot(reference, data, "xformers")
                expected_weights = cpu(reference.state_dict())
                expected_opt = optimizer_state(reference, opt)
                del reference, opt
                gc.collect()
                torch.cuda.empty_cache()
                candidate = ABGATr(2, 2, 2, 3, **kwargs).cuda().train()
                objects.append(candidate)
                candidate.load_state_dict(weights, strict=True)
                actual = snapshot(candidate, data, a.backend)
                checks = [
                    comparison(x, y) for xx, yy in zip(initial, actual) for x, y in zip(xx, yy)
                ]
                row["initial_precision"] = checks
                if not all(r["passed"] for r in checks):
                    raise ValueError("AB-GATr initial output/parameter-gradient tolerance failed")
                dim, heads = (192, 3) if a.upt == "config" else (20 * w, 4)
                core = AnchoredBranchedUPT(
                    volume_input_dim=9,
                    surface_input_dim=8,
                    dim=dim,
                    num_heads=heads,
                    blocks="pscscscscs",
                    geometry_depth=1,
                    num_volume_blocks=2,
                    num_surface_blocks=2,
                    radius=9,
                    dropout_prob=0.0,
                    pooling_mode="message_passing",
                )
                upt = AnchorOnlyUPT(core).cuda().train()
                objects.append(upt)
                row["upt_configuration"] = dict(
                    dim=dim,
                    heads=heads,
                    blocks="pscscscscs",
                    geometry_depth=1,
                    decoder_blocks=[2, 2],
                    parameters=sum(p.numel() for p in upt.parameters()),
                )
                row["gatr_configuration"] = dict(
                    **{k: v for k, v in kwargs.items() if k != "checkpoint"},
                    parameters=sum(p.numel() for p in candidate.parameters()),
                )
                opts = [
                    torch.optim.Adam(m.parameters(), lr=1e-5, eps=1e-7) for m in (candidate, upt)
                ]
                samples = []
                for i in range(a.repeats + 3):
                    pair = [None, None]
                    for side in (0, 1) if i % 2 else (1, 0):
                        pair[side] = timed(
                            (candidate, upt)[side],
                            data,
                            opts[side],
                            a.backend if side == 0 else None,
                        )
                    if i >= 3:
                        samples.append(pair)
                actual = snapshot(candidate, data, a.backend)
                final = [
                    comparison(x, y) for xx, yy in zip(expected, actual) for x, y in zip(xx, yy)
                ]
                final.extend(
                    comparison(expected_weights[k], cpu(v))
                    for k, v in candidate.state_dict().items()
                )
                actual_opt = optimizer_state(candidate, opts[0])
                final.extend(
                    comparison(expected_opt[name].get(k), actual_opt[name].get(k))
                    for name in expected_opt
                    for k in set(expected_opt[name]) | set(actual_opt[name])
                )
                passed = all(c["passed"] for c in final)
                row.update(
                    status="measured" if passed else "rejected",
                    precision_passed=passed,
                    final_precision=final,
                    samples=samples,
                    gatr_over_upt_training_time=interval(samples),
                    note="Ratio >1 means AB-UPT is faster. Models have different functions/capacities; this is not an accuracy-equivalence claim.",
                )
                del opts, candidate, upt, core, data
            except Exception as error:
                import traceback

                row.update(status="failed", error=repr(error))
                (a.out / f"{n}-{w}.error.txt").write_text(traceback.format_exc())
            rows.append(row)
            (a.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        k: v
                        for k, v in row.items()
                        if k
                        in (
                            "tokens",
                            "width",
                            "upt",
                            "status",
                            "precision_passed",
                            "gatr_over_upt_training_time",
                            "error",
                        )
                    }
                ),
                flush=True,
            )
            objects.clear()
            gc.collect()
            torch.cuda.empty_cache()
            reference = opt = candidate = upt = core = opts = data = None
            gc.collect()
            torch.cuda.empty_cache()
    if any(r["status"] != "measured" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    with torch.autograd.set_multithreading_enabled(False):
        main()
