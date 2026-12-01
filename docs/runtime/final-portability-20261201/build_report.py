"""Consolidate completed studies; this script does not run GPU experiments."""

import argparse
import csv
import hashlib
import html
import json
import shutil
from pathlib import Path


OUT = Path(__file__).resolve().parent
DOCS = OUT.parent
LINK = "https://github.com/PatRyg99/geometric-algebra-transformer/blob/b00eed5/docs/runtime/"


def load(name):
    return json.loads((DOCS / name).read_text())


def csv_rows(name):
    with (DOCS / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def table(headers, rows):
    head = "".join(f"<th>{html.escape(str(x))}</th>" for x in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(x))}</td>" for x in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--followup", type=Path, required=True)
    parser.add_argument("--mirror", type=Path)
    args = parser.parse_args()
    # Keep plotting caches inside the repository, as requested at closure.
    import os

    os.environ.setdefault("MPLCONFIGDIR", str(args.followup / "closure-matplotlib-cache"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    evidence = OUT / "evidence"
    evidence.mkdir(exist_ok=True)
    sources = [
        "optional-guards-20261201/summary.csv",
        "optional-guards-20261201/measurements.json",
        "buffer-reload-reuse-20261201/summary.csv",
        "portable-pga-20261130/summary.csv",
        "stochastic-wide-vjp-20261130/summary.csv",
        "checkpoint-native-vjp-20261130/summary.csv",
        "portable-runtime-20261130/summary.csv",
        "portable-runtime-20261130/validation.json",
        "portable-runtime-20261130/numerical-errors.json",
        "atomic-portability-20261201/abgatr-l40s.csv",
        "atomic-portability-20261201/summary.json",
        "atomic-portability-20261201/rtx-101-proof.json",
        "final-abgatr-fp32/mean-training-throughput.json",
        "final-abgatr-fp32/applied-steps.json",
        "abgatr-anchor-sweep-20261130/summary.csv",
        "abgatr-anchor-sweep-20261130/h100-summary.csv",
        "abgatr-anchor-sweep-20261130/h100-ampere-summary.csv",
    ]
    manifest = []
    for source in sources:
        path = DOCS / source
        target = evidence / source.replace("/", "--")
        shutil.copyfile(path, target)
        manifest.append(
            {
                "source": source,
                "file": target.name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    for name in ["closure-cleanup.json", "closure-tmp-cleanup.json", "remote-usage.json"]:
        shutil.copyfile(args.followup / name, evidence / name)

    guards = csv_rows("optional-guards-20261201/summary.csv")
    pga = csv_rows("portable-pga-20261130/summary.csv")
    wide = csv_rows("stochastic-wide-vjp-20261130/summary.csv")
    checkpoints = csv_rows("checkpoint-native-vjp-20261130/summary.csv")
    atomic = csv_rows("atomic-portability-20261201/abgatr-l40s.csv")
    rows = []

    def add(gpu, anchors, mv, dropout, native, optimized, alloc, reserved, status, source):
        native, optimized = float(native), float(optimized)
        rows.append(
            dict(
                gpu=gpu,
                anchors=int(anchors),
                mv=int(mv),
                scalar=4 * int(mv),
                dropout=float(dropout),
                native_ms=native,
                optimized_ms=optimized,
                speedup=native / optimized,
                allocated_gib=float(alloc),
                reserved_gib=float(reserved),
                status=status,
                evidence=source,
            )
        )

    for row in guards:
        for variant, prefix in [
            ("retained default", "default"),
            ("retained opt-in early guards", "on"),
        ]:
            add(
                row["gpu"],
                row["anchors"],
                row["mv"],
                row["dropout"],
                row["native_ms"],
                row[prefix + "_ms"],
                row[prefix + "_peak_allocated_gib"],
                row[prefix + "_peak_reserved_gib"],
                variant,
                "optional-guards-20261201/summary.csv",
            )
    for row in pga:
        if row["gpu"] in ["A40", "L40"] and row["variant"].startswith("portable-backward"):
            add(
                row["gpu"],
                row["tokens"],
                row["mv_channels"],
                row["dropout"],
                row["native_median_ms"],
                row["optimized_median_ms"],
                row["optimized_peak_allocated_gib"],
                row["optimized_peak_reserved_gib"],
                "earlier qualified retained path; not final-version rerun",
                "portable-pga-20261130/summary.csv",
            )
    for row in wide:
        if row["gpu"] in ["A40", "L40"]:
            add(
                row["gpu"],
                row["tokens"],
                row["mv_channels"],
                row["dropout"],
                row["native_median_ms"],
                row["optimized_median_ms"],
                row["optimized_peak_allocated_gib"],
                row["optimized_peak_reserved_gib"],
                "earlier qualified retained path; not final-version rerun",
                "stochastic-wide-vjp-20261130/summary.csv",
            )
    for row in checkpoints:
        add(
            row["gpu"],
            row["tokens"],
            row["mv_channels"],
            row["dropout"],
            row["native_median_ms"],
            row["optimized_median_ms"],
            row["optimized_peak_allocated_gib"],
            row["optimized_peak_reserved_gib"],
            "retained checkpoint path; both sides checkpointed",
            "checkpoint-native-vjp-20261130/summary.csv",
        )
    for row in atomic:
        if row["label"] in ["Current optimized baseline", "Atomic native-VJP128 policy"]:
            add(
                "L40S",
                15000,
                16,
                0.1,
                row["native_ms"],
                row["median_ms"],
                row["allocated_gib"],
                row["reserved_gib"],
                "retained default"
                if row["label"].startswith("Current")
                else "experimental; not activated",
                "atomic-portability-20261201/abgatr-l40s.csv",
            )
    with (OUT / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "observations.json").write_text(json.dumps(rows, indent=2) + "\n")
    (OUT / "evidence-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    def selected(mv):
        order = ["RTX 6000", "A40", "H100", "L40", "L40S"]
        return sorted(
            [
                r
                for r in rows
                if r["anchors"] == 5000
                and r["mv"] == mv
                and r["dropout"] == 0.1
                and (r["status"] == "retained default" or r["status"].startswith("earlier"))
            ],
            key=lambda r: order.index(r["gpu"]),
        )

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, mv in zip(axes, [16, 32]):
        data = selected(mv)
        bars = ax.bar(
            [r["gpu"] + ("*" if r["status"].startswith("earlier") else "") for r in data],
            [r["speedup"] for r in data],
            color="#287a9f",
        )
        ax.axhspan(2, 3, color="#55ad65", alpha=0.12)
        ax.axhline(1, color="gray", linestyle="--", linewidth=1)
        ax.bar_label(bars, labels=[f'{r["speedup"]:.2f}×' for r in data], padding=4)
        ax.set_title(f"5k anchors/pool · {mv}/{4*mv} MV/scalar")
        ax.set_ylim(0, 3.2)
        ax.grid(axis="y", alpha=0.15)
    axes[0].set_ylabel("Native / optimized median training step")
    fig.suptitle("AB-GATr FP32 · dropout 0.1 · completed retained-path observations")
    fig.text(
        0.5,
        0.01,
        "* Earlier qualified snapshot, not a final-version rerun. Different runs; no cross-device confidence claim.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.93))
    for ext in ["png", "svg"]:
        fig.savefig(OUT / ("training-speedup." + ext), dpi=170)
    plt.close(fig)

    def display(data):
        return table(
            [
                "GPU",
                "Anchors",
                "MV/scalar",
                "Dropout",
                "Native ms",
                "Optimized ms",
                "Median gain",
                "Allocated / reserved GiB",
                "Scope",
            ],
            [
                [
                    r["gpu"],
                    f'{r["anchors"]:,}',
                    f'{r["mv"]}/{r["scalar"]}',
                    r["dropout"],
                    f'{r["native_ms"]:.2f}',
                    f'{r["optimized_ms"]:.2f}',
                    f'{r["speedup"]:.3f}×',
                    f'{r["allocated_gib"]:.2f} / {r["reserved_gib"]:.2f}',
                    r["status"],
                ]
                for r in data
            ],
        )

    usage = load("atomic-portability-20261201/summary.json")
    accounting = json.loads((args.followup / "remote-usage.json").read_text())
    clean = json.loads((args.followup / "closure-tmp-cleanup.json").read_text())
    conclusion = {
        "closed_at_user_request": True,
        "goal_met": False,
        "library_head_before_report": "b00eed5",
        "last_retained_runtime_change": "0ea74e5",
        "native_commit": "6afc26f26b8fcf51136ae8c1d264a36e14b6e497",
        "new_runtime_activation_at_close": False,
        "new_gpu_runs_at_close": 0,
        "full_final_version_device_shape_grid_completed": False,
        "fp32_tolerance": {"atol": 1e-5, "rtol": 1.3e-6},
        "bf16_tolerance": {"atol": 1e-5, "rtol": 0.016},
        "new_bf16_performance_qualified": False,
        "pending_h100_jobs": accounting["pending_jobs"],
        "pending_eemcs_jobs": accounting["eemcs_pending_jobs"],
        "recorded_h100_gpu_hours": accounting["total_gpu_hours"],
        "recorded_eemcs_gpu_hours": accounting["eemcs_total_gpu_hours"],
        "removed_tmp_top_level_entries": len(clean["removed_paths"]),
        "tmp_evidence_archive_bytes": clean["archive_bytes"],
        "atomic_l40s_increment": usage["current_to_atomic_increment"],
    }
    assert not accounting["pending_jobs"] and not accounting["eemcs_pending_jobs"]
    (OUT / "conclusion.json").write_text(json.dumps(conclusion, indent=2) + "\n")
    evidence_links = " · ".join(
        f'<a href="evidence/{html.escape(m["file"])}">{html.escape(m["source"])}</a>'
        for m in manifest
    )
    command = (" " + chr(92) + chr(10)).join(
        [
            "CUDA_VISIBLE_DEVICES=0 python benchmarks/benchmark_abgatr_reproducibility.py",
            "  --native-root /path/to/pristine-gatr --application-root /path/to/VASCUL-AID",
            "  --out /path/to/results-p01 --tokens 1000 5000 10000 15000 --widths 8 16 32",
            "  --dropout 0.1 --trials 3 --library-block-graphs --stochastic-block-graphs",
            "  --active-grade-dropout --experimental-portable",
        ]
    )
    report = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<title>GATr optimization closure — 1 December 2026</title>
<style>body{{font:16px/1.55 system-ui;max-width:1220px;margin:36px auto;padding:0 20px;color:#19232d}}img{{max-width:100%}}table{{border-collapse:collapse;font-size:13px;width:100%;margin:16px 0}}td,th{{border-bottom:1px solid #ddd;padding:8px;text-align:left}}pre{{background:#f3f5f6;padding:16px;overflow:auto}}.notice{{border-left:4px solid #cb8528;padding:12px;background:#fff8eb}}a{{color:#176a95}}</style>
<h1>GATr optimization: final measured gains and closure</h1>
<p class="notice"><strong>Stopped at the user's request. The consistent 2–3× target across all devices, widths and token counts was not achieved.</strong>
This report consolidates completed experiments; no new GPU experiments were launched at closure.
It is not a new final-version full-grid qualification. Slower or unqualified prototypes were not promoted.</p>
<p>All headline tables measure <strong>regular AB-GATr full FP32 training</strong>, not isolated attention and not ABGATrOptimized.
Both sides enable application runtime optimizations and CUDA graphs. Native is pristine Qualcomm 6afc26f.
Prepared synthetic inputs have no extra queries, four attention heads, and scalar width four times MV width.
Timed work includes zero-grad, forward, loss, backward and Adam. Data loading, anchor/radius preparation,
JIT and CUDA capture are excluded. Results are not whole-epoch or real-data AAA profiler speedups.</p>
<h2>Retained paths: measured device and width coverage</h2>
<p>The following 5k/dropout-0.1 table uses the latest retained-default observations available for RTX 6000,
H100 and L40S. A40 and L40 rows are earlier qualified retained-path snapshots, explicitly marked;
they were not rerun with the final optional-guard commit. No best-of-switch selection is hidden in this table.</p>
<img src="training-speedup.svg" alt="Retained path speedups across five GPUs at 5k anchors, for 16 and 32 MV channels">
{display(selected(16) + selected(32))}
<p>These are medians, not statistical guarantees. Most cells are one trial with 3 warmups and 15 measured steps.
Local native references in the optional-guard study are pinned matching archives; remote controls were fresh
within the same allocation. Within-run bootstrap intervals do not establish between-run reproducibility.
L40S 5k/16/dropout-0.1 also measured 1.58× in an earlier buffer-reuse run, versus 2.05× in the later default
control. The discrepancy is preserved in the evidence and remains unresolved; 2.05× is not a guaranteed floor.</p>
<h2>Larger token pools and dropout 0.0</h2>
{display([r for r in rows if r['anchors'] > 5000 and not r['status'].startswith('experimental')]
         + [r for r in rows if r['dropout'] == 0 and r['anchors'] == 5000 and not r['status'].startswith('retained opt-in')])}
<p>Both sides are checkpointed in the 10k/32-channel rows. The retained checkpoint VJP improves the earlier
RTX dropout-0.1 result from 1.40× to 2.08× versus the same pinned native reference; H100 is 1.59×.
At 15k/16/dropout-0.1, the fresh L40S production comparison is only 1.31×. These counterexamples prevent
a general 2–3× claim. Earlier 1k/5k/10k/15k grids for 8/32, 16/64 and 32/128 remain in the evidence;
they do not become final-version qualification by inclusion here. Failed/OOM cells remain failures.</p>
<h2>Optional early guard publication</h2>
{display([r for r in rows if r['status'].startswith('retained opt-in')])}
<p><code>early_guards=True</code> schedules later host work after numerical guards complete while CUDA finishes
the remaining graph work. It defaults <strong>False</strong>. At 5k/16/dropout-0.1 it reaches 2.70× on RTX and
2.38× on H100, but regresses L40S from 345.68 to 358.48 ms in the final allocation. It is an option, not
an automatically proven universal improvement. Normal graph consumers remain stream ordered.</p>
<h2>What remains in the library</h2>
<ul><li>Optional module/block training replay with owned outputs/gradients, shared CUDA graph pools,
dropout RNG ownership and native fallbacks for unsupported, partial, repeated or higher-order calls.</li>
<li>Compact Q/K assembly and packing, removal of known zero padding (160→128 features in the 16/64 family),
fused normalization/views and active-grade dropout using native mask sampling.</li>
<li>Guarded compensated attention backward and optional probability caching. Checkpoint recomputation
preserves native forward while retaining eligible guarded VJPs; wide stochastic paths have separate qualification.</li>
<li>Guarded sparse PGA products/adjoints, native reduction ordering where required, and owned portable
PGA backward. Unsupported or unsafe values retain native computation.</li>
<li>Byte-identical buffer reload reuse: avoids duplicate captures without changing normal cache-hit work.
This primarily improves capture lifecycle and reserved memory, not model FLOPs.</li>
<li>Optional early guard publication, first-use resource/dispatch logs, existing Ampere additions and reproducible
benchmark tooling. Interfaces, state-dict keys and checkpoint loading are preserved. User experiments were not edited.</li></ul>
<p>The last retained runtime patch is 0ea74e5; later commits report controls and improve benchmark evidence.
The checkout before this closing report is b00eed5. No experimental source archive was installed at closure.</p>
<h2>Memory, FLOPs and backward versus forward</h2>
<p>Graph replay removes no nominal matrix FLOPs; it reduces Python/dispatch/launch and copy overhead.
Known-zero removal reduces eligible Q/K feature products by 20%, not total model FLOPs.
Sparse source-level arithmetic counts and each earlier incremental training comparison are retained in
<a href="evidence/final-abgatr-fp32--applied-steps.json">applied steps</a>. Their ratios came from different
experiments and must not be multiplied into a common-baseline total. Compensated high/residual products
can increase arithmetic while using faster matrix units; FP32 public tensors do not mean every internal product is FP32.</p>
<p>Both passes improved. In the retained 5k/16/dropout-0.1 portable study, RTX forward was 476.81→335.60 ms
(1.42×), backward 1497.37→423.50 ms (3.54×), total 2.56×. H100 forward was 246.07→122.51 ms (2.01×),
backward 330.42→137.39 ms (2.40×), total 2.17×. Phase medians do not sum to a median step;
CUDA-event phases can include host scheduling gaps and do not prove an optimizer arithmetic change.</p>
<p>Caching stays on/off configurable, requested on by default, with admission bounded by physical/configured
memory, reserve, shape and graph ownership. At H100 5k/16/dropout-0.1, caching measured 2.17× with
16.47 GiB allocated / 18.64 GiB reserved. The native-attention fallback measured 1.92× with
6.64 / 7.21 GiB. Native allocated 6.59 GiB. This is a runtime/VRAM tradeoff, not a memory saving.
Identical-buffer reuse subsequently reduced reserved memory in its measured cells, e.g. H100 18.64→17.94 GiB,
with essentially unchanged throughput. Fixed 8-GiB reserves are not universally safe: a 15k RTX repeat OOMed.</p>
<h2>Why gains do not scale uniformly</h2>
<p>Native fused attention is already much faster on newer GPUs, shrinking relative gains from launch removal.
The 16/64 family has more qualified centered-attention/reduced-product arithmetic than widths 8 and 32.
Probability/workspace storage grows quadratically with anchors, changing cache and checkpoint regimes.
Feature width changes register pressure, occupancy, head packing and required compensated products.
Guard failures trigger native recomputation. Host scheduling and allocator/capture state also affect the
observed end-to-end time; collected telemetry does not establish a single clock/power explanation.</p>
<p>Retained admission uses architecture, software support, memory and tensor properties; it does not select
arithmetic by GPU marketing name. First-use logs show selected paths. The resource autotuner, row-planar
pipeline, sparse projection adjoints, bounded query chunks, cold-cache reclaim and separate backward graph
pools were investigated. None established a transferable end-to-end advantage sufficient for promotion.</p>
<h2>Final experimental attention result — not activated</h2>
{display([r for r in rows if r['status'].startswith('experimental')])}
<p>The new joint-atomic linear-workspace backward is 4.7% faster than the current L40S 15k/16 control,
but only 1.37× versus native, in one trial. H100 15k/16 isolated backward is 105.85 ms with the atomic
candidate versus 50.56 ms with the existing buffered strategy; the wide candidate also regresses.
It therefore stays in a frozen experimental archive, disabled. The deterministic fallback uses separate non-atomic kernels.</p>
<p>Sharing QK and probability-adjoint products saves 33.75% of tensor-product FLOPs versus the preceding
duplicated compensated kernels at D=128,V=160,P=2; this is not a measured reduction versus native CUDA.
It avoids a 6.706-GiB score tape for four heads, 30k queries and 15k keys; native fused attention also has
linear storage. Full-model allocated memory was effectively unchanged versus the current L40S baseline.
Four/eight-warp and larger-tile local variants were slower or failed compilation, and were rejected.
An unused native-CUDA rewrite copy contained no implemented kernel and was removed.</p>
<h2>Numerical qualification and limits</h2>
<p>FP32 retains atol=1e-5, rtol=1.3e-6; BF16 uses atol=1e-5, rtol=0.016, with FP32 master/Adam states
checked at FP32 tolerance. Integer/RNG states are exact. Seeds reset before matched native/candidate
updates and change between updates; actual dropout mask hashes were checked in separate untimed audits.</p>
<p>Retained checkpoint regression: 1,398 passed, 74 hardware/stack skips, no failures.
The earlier portable suite had 1,387 passed and 74 skips. Later patches have their own targeted checks;
there was no new broad suite at closure. The optional-guard final suite had 124 unique local cases plus
H100/L40S targeted validation. Its measured arms pass 5,387 full-model comparisons each.
Retained portable 101-update proofs passed 450,460 per-update comparisons on RTX and H100 separately,
with three changing fixtures. Worst recorded output and parameter absolute differences were 2.86e-6
and 4.54e-6 respectively; these are finite-run checks, not a universal bound.</p>
<p>The final experimental source passed 109 tests on each of RTX/H100/L40S, a local 101-update proof
(450,460 plus 5,411 initial/final checks), all 54 kernel arms, and four L40S model arms.
This establishes scoped numerical validity, not transferable performance. BF16 has no newly qualified
training speedup: native BF16 controls themselves showed reproducibility problems with the default H100
backward. A deterministic control passed, but does not establish a candidate gain. No tolerance was widened.</p>
<h2>Earlier RTX headline in the open report</h2>
<p>The earlier cached 16/64 report measured 3.483× at 5k and 3.919× at 10k by median; mean/total-time
ratios over the same 98 updates were 3.356× and 3.841×. Optimized allocated VRAM was 15.41 and
14.53 GiB. These remain historical measurements of that recorded configuration, not a guarantee for
the later stochastic/portable settings or other GPUs. See the exact earlier report and its runtime settings.</p>
<h2>Reproduction</h2>
<p>From the optimization checkout, using the project environment and a pristine native checkout:</p>
<pre>{html.escape(command)}</pre>
<p>Run separately with <code>--dropout 0.0</code>. Add <code>--early-guards</code> to evaluate that optional
switch independently; add <code>--no-cache-probabilities</code> for the cache-off comparison.
Keep reserve/checkpoint policies identical for comparisons. The script prints GPU type and records source
identity, dispatch, both passes, Adam, raw timings, precision and peak allocated/reserved VRAM.
Hardware/stack admission is not numerical qualification. The full command is provided for future reproduction,
not run at closure. This report can be rebuilt CPU-only with the adjacent build_report.py.</p>
<h2>Evidence, cleanup and completion status</h2>
<p><a href="summary.csv">Consolidated CSV</a> · <a href="observations.json">Observations</a> ·
<a href="conclusion.json">Machine-readable conclusion</a> · <a href="evidence-manifest.json">Evidence hashes</a>.
{evidence_links}</p>
<p>Recorded allocations in this portability ledger total {accounting['total_gpu_hours']:.3f} H100 GPU hours
and {accounting['eemcs_total_gpu_hours']:.3f} EEMCS GPU hours. All owned allocations are terminal and
both pending lists are empty. No new allocations were submitted for closure.</p>
<p>Cleanup removed 101 generated reference tensors (2,705,140,570 bytes) after completed qualification,
plus an unused prototype. Then {len(clean['removed_paths'])} owned GATr /tmp entries were cleared;
useful source, logs and evidence were archived inside the repository in a {clean['archive_bytes']/1e6:.1f}-MB
compressed archive. Generated tensor/compiler caches were excluded. Existing frozen source archives,
comparison summaries, initial/final artifacts, user data and unrelated temporary files remain.
The /tmp compatibility symlink and lock remain; no new /tmp files were written during this cleanup/report.
The comparison summaries record checks completed before reference-cache removal; they are not claims
that the deleted raw tensors remain downloadable. Hashes and reproduction tools are preserved.</p>
<p>Related detailed reports:
<a href="{LINK}optional-guards-20261201/README.md">optional guard controls</a> ·
<a href="{LINK}buffer-reload-reuse-20261201/README.md">buffer reuse</a> ·
<a href="{LINK}atomic-portability-20261201/report.html">atomic study and frozen source</a> ·
<a href="{LINK}cold-reclaim-20261201/report.html">negative memory controls</a> ·
<a href="{LINK}abgatr-anchor-sweep-20261130/report.html">earlier full-grid figures</a> ·
<a href="{LINK}final-abgatr-fp32/report.html">earlier RTX headline and applied increments</a>.</p>
</html>"""
    (OUT / "report.html").write_text(report)
    # Keep generated SVG/HTML whitespace clean without changing content.
    for path in OUT.glob("*.svg"):
        path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
    if args.mirror:
        args.mirror.mkdir(parents=True, exist_ok=True)
        for path in OUT.iterdir():
            if path.name == "build_report.py":
                continue
            target = args.mirror / path.name
            if path.is_dir():
                shutil.copytree(path, target, dirs_exist_ok=True)
            else:
                shutil.copyfile(path, target)
    print(
        json.dumps(
            {"report": str(OUT / "report.html"), "observations": len(rows), "goal_met": False}
        )
    )


if __name__ == "__main__":
    main()
