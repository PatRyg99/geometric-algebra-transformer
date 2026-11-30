#!/usr/bin/env python3
"""Compile compensated FP32 kernels for Ampere/Hopper without executing them.

This checks code generation and shared-memory limits, not precision or speed.
Use profile_library_training.py --experimental-ampere on SM80/86, or
benchmark_abgatr_reproducibility.py --experimental-hopper on SM90 next.
"""
import argparse
import hashlib
import inspect
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from gatr.primitives import _compensated_attention_kernels as matrix
from gatr.primitives._attention_score_adjoint import _multiply_pack
from gatr.primitives._centered_attention_forward import _forward as _centered_forward
from gatr.primitives._centered_attention_forward import _pack as _bounded_pack
from gatr.primitives._attention_signal_budget import _value_bounds, _value_stats
from gatr.primitives._streaming_word_forward import _forward


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--targets", nargs="+", type=int, choices=(80, 86, 89, 90), default=[80, 86, 89])
    a = p.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    rows = []

    def build(target, width, role, function, signature, constants, warps=4, stages=1, fusion=True):
        row = dict(target=target, width=width, role=role, executed=False)
        try:
            # Keep new constexpr/default operands synchronized with the real
            # launch rather than reporting a stale harness assertion as a
            # target compiler failure.
            defaults = {
                name: parameter.default
                for name, parameter in inspect.signature(function.fn).parameters.items()
                if parameter.default is not inspect.Parameter.empty and name not in signature
            }
            constants = {**defaults, **constants}
            assert set(function.arg_names) == set(signature) | set(constants)
            obj = triton.compile(
                ASTSource(function, signature, constants),
                target=GPUTarget("cuda", target, 32),
                options=dict(num_warps=warps, num_stages=stages, enable_fp_fusion=fusion),
            )
            # NVIDIA Hopper tuning guide: 227 KiB maximum shared memory/block.
            # https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html
            limit = {80: 163840, 86: 101376, 89: 101376, 90: 227 * 1024}[target]
            row.update(
                status="compiled",
                shared_bytes=obj.metadata.shared,
                shared_fits=obj.metadata.shared <= limit,
                block_limit_bytes=limit,
                ptx_sha256=hashlib.sha256(obj.asm["ptx"].encode()).hexdigest(),
            )
        except Exception as error:
            row.update(status="failed", error=repr(error))
        rows.append(row)
        a.out.write_text(json.dumps(rows, indent=2) + "\n")
        print(json.dumps(row), flush=True)

    for target in a.targets:
        for w in (8, 16, 32):
            n, dq, dv = 5000, 8 * w, 10 * w
            signature = {
                key: dtype
                for key, dtype in zip(
                    _forward.arg_names[:12],
                    ["*fp16", "*fp16", "*fp32"] * 3 + ["*fp32", "*fp32", "*i1"],
                )
            }
            values = (
                n,
                n,
                dq,
                dv,
                n * dq,
                dq,
                1,
                n * dq,
                dq,
                1,
                n * dv,
                dv,
                1,
                dv**-0.5,
                64,
                32,
                dq,
                dv - dq,
                0.01,
            )
            build(
                target,
                w,
                "streaming_forward",
                _forward,
                signature,
                dict(zip(_forward.arg_names[12:], values)),
                fusion=False,
            )
            if w in (8, 16):
                centered_signature = {
                    **dict(
                        zip(
                            _centered_forward.arg_names[:12],
                            ["*fp16", "*fp16", "*fp32"] * 3 + ["*fp32", "*fp32", "*i1"],
                        )
                    ),
                    "OFFSET": "*fp32",
                }
                centered_values = (*values[:-1], 0.0101)
                build(
                    target,
                    w,
                    "centered_streaming_forward",
                    _centered_forward,
                    centered_signature,
                    dict(zip(_centered_forward.arg_names[13:], centered_values)),
                    fusion=False,
                )
                build(
                    target,
                    w,
                    "bounded_forward_pack",
                    _bounded_pack,
                    dict(X="*fp32", H="*fp16", L="*fp16"),
                    dict(N=n, F=dv, SH=n * dv, SN=dv, SF=1, B=4096),
                    fusion=False,
                )
            for role in ("QK", "PV", "DV", "DQ", "DK", "DP_fused"):
                if role == "QK":
                    m, nout, k, wa = n, n, dq, False
                    astride = (m * k, k, 1)
                    bstride = (nout * k, 1, k)
                elif role == "DP_fused":
                    m, nout, k, wa = n, n, dv, False
                    astride = (m * k, k, 1)
                    bstride = (nout * k, 1, k)
                else:
                    m, nout, k, wa = n, dv if role in ("PV", "DV") else dq, n, True
                    astride = (m * k, 1, m) if role in ("DV", "DK") else (m * k, k, 1)
                    bstride = (k * nout, nout, 1)
                config = matrix.TABLE[(n, w, "DP" if role == "DP_fused" else role)]
                bm, bn, bk, warps, stages, group, split = config
                if target == 90:
                    warps = min(warps, 4)
                if wa:
                    stages = 1
                constants = dict(
                    M=m,
                    N=nout,
                    K=k,
                    ab=astride[0],
                    am=astride[1],
                    ak=astride[2],
                    bb=bstride[0],
                    bk=bstride[1],
                    bn=bstride[2],
                    WA=wa,
                    WB=False,
                    BM=bm,
                    BN=bn,
                    BK=bk,
                    GM=group,
                    SPLIT=split,
                )
                signature = dict(
                    AH="*i32" if wa else "*fp16",
                    AL="*i32" if wa else "*fp16",
                    AS="*fp32",
                    BH="*fp16",
                    BL="*fp16",
                    BS="*fp32",
                    C="*fp32",
                )
                if role == "DP_fused":
                    signature.update(C="*i32", PW_SOURCE="*i32", DELTA="*fp32")
                    ps = 2.0 ** -(n - 1).bit_length()
                    constants.update(PS=ps, SS=128.0 * ps, SCALE=dv**-0.5)
                constants["PRODUCTS"] = 3
                for products in (
                    (3, 1, 2)
                    if role in ("DV", "DQ", "DK")
                    else ((3, 1) if role == "DP_fused" else (3,))
                ):
                    build(
                        target,
                        w,
                        role + f"_products{products}",
                        _multiply_pack if role == "DP_fused" else matrix._tuned_mm,
                        signature,
                        {**constants, "PRODUCTS": products},
                        warps,
                        stages,
                    )
            total = 2 * n
            bf = triton.next_power_of_2(dv)
            np = triton.cdiv(total, 64)
            build(
                target,
                w,
                "value_statistics",
                _value_stats,
                dict(X="*fp32", S="*fp32", P="*fp32"),
                dict(N=total, F=dv, SH=total * dv, SN=dv, SF=1, BF=bf, BR=64, NP=np),
                warps=8,
                fusion=False,
            )
            build(
                target,
                w,
                "value_bounds",
                _value_bounds,
                dict(P="*fp32", FLAGS="*i1"),
                dict(N=total, F=dv, BF=bf, NP=np, BP=triton.next_power_of_2(np), BT=16),
                fusion=False,
            )
    if any(row["status"] != "compiled" or not row.get("shared_fits", False) for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
