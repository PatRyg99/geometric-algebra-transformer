"""Compile streaming kernels for SM80/86 without claiming a hardware execution."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from gatr.primitives._streaming_attention import _delta, _dkv, _dq, _forward, tiles


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--targets", nargs="+", type=int, choices=(80, 86), default=[80, 86])
    p.add_argument("--compact", action="store_true")
    args = p.parse_args()
    rows = []
    for target in args.targets:
        for precision in ("ieee", "tf32x3"):
            for width in (8, 16, 32):
                d = 10 * width
                dq = 8 * width if args.compact else d
                nq = nk = 5000
                h = 4
                bm, bn = tiles(dq, d, precision, (target // 10, target % 10))
                bq = triton.next_power_of_2(dq)
                bv = triton.next_power_of_2(d)
                # Explicit scalar/stride metadata are compile-time constants.
                qs = (nq * dq, dq, 1)
                ks = (nk * dq, dq, 1)
                vs = (nk * d, d, 1)
                gs = (nq * d, d, 1)
                kernels = [
                    (
                        _forward,
                        5,
                        (nq, nk, dq, d, *qs, *ks, *vs, d**-0.5, precision, bm, bn, bq, bv),
                    ),
                    (_delta, 3, (nq, d, *gs, bv)),
                    (
                        _dq,
                        7,
                        (nq, nk, dq, d, *qs, *ks, *vs, *gs, d**-0.5, precision, bm, bn, bq, bv),
                    ),
                    (
                        _dkv,
                        8,
                        (nq, nk, dq, d, *qs, *ks, *vs, *gs, d**-0.5, precision, bm, bn, bq, bv),
                    ),
                ]
                for function, pointers, values in kernels:
                    row = dict(
                        target=target,
                        precision=precision,
                        width=width,
                        compact=args.compact,
                        kernel=function.__name__,
                        executed=False,
                    )
                    try:
                        signature = {name: "*fp32" for name in function.arg_names[:pointers]}
                        constants = dict(zip(function.arg_names[pointers:], values))
                        assert len(constants) + pointers == len(function.arg_names)
                        obj = triton.compile(
                            ASTSource(function, signature, constants),
                            target=GPUTarget("cuda", target, 32),
                            options={"num_warps": 4, "num_stages": 1},
                        )
                        limit = 163840 if target == 80 else 101376
                        row.update(
                            status="compiled",
                            shared_bytes=obj.metadata.shared,
                            block_limit_bytes=limit,
                            shared_fits=obj.metadata.shared <= limit,
                        )
                    except Exception as error:
                        row.update(status="failed", error=repr(error))
                    rows.append(row)
                    print(json.dumps(row), flush=True)
                    args.out.parent.mkdir(exist_ok=True, parents=True)
                    args.out.write_text(json.dumps(rows, indent=2) + "\n")
    if any(r["status"] == "failed" for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
