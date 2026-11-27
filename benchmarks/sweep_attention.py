#!/usr/bin/env python3
"""Run each attention size/channel configuration in a fresh process."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", nargs="+", type=int, default=[500, 1000, 2000, 5000, 10000])
    parser.add_argument("--widths", nargs="+", type=int, default=[8, 16, 32])
    parser.add_argument("--backends", nargs="+", default=["compact", "sdpa", "compact_sdpa"])
    parser.add_argument("--baseline", default="xformers")
    parser.add_argument("--baseline-features", default="")
    parser.add_argument("--repeats", type=int, default=31)
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--scope", choices=["core", "geometric"], default="geometric")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--adjoint-scale", type=float, default=1.0)
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--multiquery", action="store_true")
    parser.add_argument("--compile-policy", default="default")
    parser.add_argument("--candidate-features", default="")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    index = []
    script = Path(__file__).with_name("profile_attention_5k.py")
    for tokens in args.tokens:
        for width in args.widths:
            case = args.out / f"{tokens}-{width}"
            case.mkdir(exist_ok=True)
            command = [
                sys.executable,
                str(script),
                "--tokens",
                str(tokens),
                "--widths",
                str(width),
                "--blocks",
                str(args.blocks),
                "--scope",
                args.scope,
                "--backends",
                *args.backends,
                "--repeats",
                str(args.repeats),
                "--baseline",
                args.baseline,
                "--baseline-features",
                args.baseline_features,
                "--adjoint-scale",
                str(args.adjoint_scale),
                "--candidate-features",
                args.candidate_features,
                "--out",
                str(case),
            ]
            if args.trace:
                command.append("--trace")
            if args.multiquery:
                command.append("--multiquery")
            if args.compile:
                command += ["--compile", "--compile-policy", args.compile_policy]
            with (case / "run.log").open("w") as log:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            row = dict(
                tokens=tokens,
                width=width,
                scalars=4 * width,
                returncode=result.returncode,
                results=str(case / "results.json"),
            )
            index.append(row)
            (args.out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
            print(json.dumps(row), flush=True)
    if any(row["returncode"] for row in index):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
