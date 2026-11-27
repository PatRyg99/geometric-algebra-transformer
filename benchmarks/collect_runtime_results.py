"""Merge profiler output into compact, portable runtime-report evidence."""
import argparse
import datetime
import hashlib
import json
import re
import statistics
from pathlib import Path


def checks(value):
    if isinstance(value, dict):
        if "passed" in value:
            yield value
        for key, item in value.items():
            if key != "passed":
                yield from checks(item)
    elif isinstance(value, list):
        for item in value:
            yield from checks(item)


def summarize(group, row, folder):
    n = row.get(
        "anchors_per_branch",
        row.get("tokens", row.get("n", row.get("config", {}).get("queries_per_block"))),
    )
    width = row["width"]
    samples = row.get("samples", [])
    result = dict(
        group=group,
        tokens=n,
        width=width,
        scalars=4 * width,
        status=row["status"],
        revision="final",
    )
    values = []
    for key in (
        "precision",
        "stress_precision",
        "updated_precision",
        "initial_precision",
        "final_precision",
        "baseline_precision",
    ):
        values += list(checks(row.get(key, [])))
    passed = bool(row.get("precision_passed")) and all(v["passed"] for v in values)
    result.update(
        precision_passed=passed,
        accepted=row["status"] == "measured" and passed,
        checked_tensors=len(values),
        failed_checks=sum(not v["passed"] for v in values),
        max_absolute_error=max((v.get("max_absolute") or 0.0 for v in values), default=None),
    )
    if group.startswith("upt"):
        ratio = row.get("gatr_over_upt_training_time", {})
        result.update(
            ga_to_upt_ratio=ratio.get("median"),
            ga_parameters=row.get("gatr_configuration", {}).get("parameters"),
            upt_parameters=row.get("upt_configuration", {}).get("parameters"),
        )
    elif row.get("speedup"):
        ratio = row["speedup"]
        result.update(
            speedup=ratio["median"] if isinstance(ratio, dict) else ratio,
            ci_low=(
                ratio.get("ci95") if isinstance(ratio, dict) else row.get("ci95", [None, None])
            )[0],
            ci_high=(
                ratio.get("ci95") if isinstance(ratio, dict) else row.get("ci95", [None, None])
            )[1],
        )
    if samples:
        result["timing_pairs"] = len(samples)
        result["wall_ms_samples"] = [[pair[0]["wall_ms"], pair[1]["wall_ms"]] for pair in samples]
        for side, label in ((0, "baseline"), (1, "candidate")):
            for key in (
                "wall_ms",
                "forward_ms",
                "backward_ms",
                "optimizer_ms",
                "peak_bytes",
                "extra_peak_bytes",
            ):
                vals = [pair[side][key] for pair in samples if key in pair[side]]
                result[label + "_" + key] = statistics.median(vals) if vals else None
        paths = {}
        for pair in samples:
            for key, value in pair[1].get("dispatch", {}).items():
                paths[key] = paths.get(key, 0) + value / len(samples)
        result["dispatch"] = paths
    if group == "pristine" and result["accepted"]:
        precision_path = folder / f"{n}-{width}" / "compensated_backward" / "precision.json"
        if precision_path.exists():
            comparisons = json.loads(precision_path.read_text())
            result["checked_tensors"] = len(comparisons)
            result["failed_checks"] = sum(not c["passed"] for c in comparisons)
            result["max_absolute_error"] = max(
                (c.get("max_absolute") or 0.0 for c in comparisons), default=None
            )
            result["accepted"] = result["accepted"] and not result["failed_checks"]
        for mode, label in (("native", "baseline"), ("compensated_backward", "candidate")):
            worker = folder / f"{n}-{width}" / mode / "result.json"
            if not worker.exists():
                continue
            data = json.loads(worker.read_text())
            result[label + "_peak_bytes"] = data.get("peak_bytes")
            result[label + "_wall_ms_samples"] = [s["wall_ms"] for s in data["samples"]]
            for key in ("wall_ms", "forward_ms", "backward_ms", "optimizer_ms"):
                vals = [s[key] for s in data["samples"] if key in s]
                if vals:
                    result[label + "_" + key] = statistics.median(vals)
    for phase in ("forward", "backward"):
        a = result.get("baseline_" + phase + "_ms")
        b = result.get("candidate_" + phase + "_ms")
        if a and b:
            result[phase + "_speedup"] = a / b
    a = result.get("baseline_peak_bytes")
    b = result.get("candidate_peak_bytes")
    if a is None:
        a = result.get("baseline_extra_peak_bytes")
    if b is None:
        b = result.get("candidate_extra_peak_bytes")
    if a is not None and b is not None:
        result["memory_saved_MiB"] = (a - b) / 2**20
    if not result["accepted"]:
        result["reason"] = str(row.get("reason", row.get("error", "Native reference unavailable")))[
            :400
        ]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", nargs=2, action="append", metavar=("GROUP", "FOLDER"), default=[]
    )
    parser.add_argument("--validation-root", type=Path)
    parser.add_argument(
        "--out", type=Path, default=Path("docs/runtime/attention-runtime/results.json")
    )
    args = parser.parse_args()
    data = (
        json.loads(args.out.read_text())
        if args.out.exists()
        else dict(measurements=[], validation=[])
    )
    rows = data["measurements"]
    for group, directory in args.input:
        folder = Path(directory)
        paths = (
            [folder / "results.json"]
            if (folder / "results.json").exists()
            else sorted(folder.glob("*/results.json"))
        )
        for path in paths:
            for row in json.loads(path.read_text()):
                record = summarize(group, row, folder)
                rows = [
                    r
                    for r in rows
                    if (r["group"], r["tokens"], r["width"])
                    != (group, record["tokens"], record["width"])
                ]
                rows.append(record)
    if args.validation_root:
        base = args.validation_root
        validation = []
        log = base / "final-commit-regression.log"
        if not log.exists():
            log = base / "final-regression.log"
        text = log.read_text() if log.exists() else ""
        summary = [line for line in text.splitlines() if re.match(r"^\d+ (passed|failed)", line)]
        validation.append(
            dict(
                check="Retained complete suite",
                status="passed" if summary and "failed" not in summary[-1] else "pending",
                details=summary[-1] if summary else "Running",
            )
        )
        for name in (
            "long101",
            "abgatr-probability-word-join-loss10",
            "abgatr-probability-word-join-loss100",
            "abgatr-probability-word-join-checkpoint10k",
            "abgatr-probability-compile-loss100",
        ):
            path = base / name / "results.json"
            observed = json.loads(path.read_text()) if path.exists() else []
            ok = bool(observed) and all(
                r.get("status") == "measured"
                and r.get("precision_passed")
                and r.get("updated_precision", {}).get("passed")
                for r in observed
            )
            details = "Outputs, gradients, parameters and Adam states" if observed else "Running"
            if ok and observed[0].get("speedup"):
                details += f"; matched training ratio {observed[0]['speedup']['median']:.3f}x"
            validation.append(
                dict(
                    check=name,
                    status="passed" if ok else ("failed" if observed else "pending"),
                    details=details,
                )
            )
        audit_path = base / "final-finiteness.json"
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
            validation.append(
                dict(
                    check="Final pristine tensor finiteness",
                    status="passed" if audit["passed"] else "failed",
                    details=f"{audit['archives']} archives / {audit['tensors']} tensors",
                )
            )
        data["validation"] = validation
    root = Path(__file__).resolve().parents[1]
    data.update(
        generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        production_sha256={
            str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / "gatr").rglob("*.py"))
        },
        measurements=sorted(rows, key=lambda r: (r["group"], r["tokens"], r["width"])),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2) + "\n")
    print("Wrote", len(rows), "compact measurement records")


if __name__ == "__main__":
    main()
