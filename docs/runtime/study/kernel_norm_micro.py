"""Compare no-grad normalization with and without the exact gain-one fast path."""
import argparse
import json
from pathlib import Path

import torch

from kernel_norm_graph import bits, measure
from network_compare import setup_device
from paired import WIDTHS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    setup_device(args.checkout.resolve(), device)

    from gatr.primitives.normalization import equi_layer_norm
    from gatr.utils import fused_cuda

    rows = []
    with torch.no_grad():
        for width in WIDTHS:
            x = torch.randn(1536, width, 16, device=device)
            fused_cuda._REQUESTED = frozenset()
            baseline = equi_layer_norm(x)
            fused_cuda._REQUESTED = frozenset({"norm"})
            assert fused_cuda.enabled("norm", device)
            assert torch.equal(bits(baseline), bits(equi_layer_norm(x)))
            del baseline
            samples = []
            for iteration in range(39):
                row = [None, None]
                for side in ((0, 1) if iteration % 2 else (1, 0)):
                    fused_cuda._REQUESTED = frozenset({"norm"} if side else ())
                    row[side] = measure(lambda: equi_layer_norm(x), device, 16)
                if iteration >= 4:
                    samples.append(row)
            rows.append(dict(width=width, scalars=4*width, case="inference", exact=True, samples=samples))
            args.out.write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
