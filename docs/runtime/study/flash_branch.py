"""Confirm branch dispatch inside AB-GATr and quantify FP32 error of its rank-three product."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import torch

from paired import ROOT, WIDTHS, make_case, tensors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sys.path[:0] = [str(args.checkout.resolve()), str(ROOT), str(ROOT / "src")]
    from gatr.primitives import ops
    from gatr.primitives.bilinear import geometric_product
    from feasibility import differences

    assert Path(ops.__file__).resolve().parents[2] == args.checkout.resolve()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)

    results = []
    for width in WIDTHS:
        torch.manual_seed(width + 6017)
        x, y = (torch.randn(1024, width, 16, device=device, requires_grad=True) for _ in range(2))
        # Unsqueezing selects the branch's unmodified stock einsum.
        a = geometric_product(x[None], y[None])[0]
        b = geometric_product(x, y)
        cotangent = torch.randn_like(a)
        ga = torch.autograd.grad(a, (x, y), cotangent)
        gb = torch.autograd.grad(b, (x, y), cotangent)
        row = dict(width=width, scalars=4*width, output=differences(a, b),
                   gradients=[differences(u, v) for u, v in zip(ga, gb)])

        call, model = make_case("abgatr", width, 1024, device)
        model.train()
        shapes = Counter()
        calls = Counter()
        def monitor(operation, func):
            def wrapper(*operands):
                calls[operation] += 1
                if operation == "forward":
                    shapes[tuple(operands[0].shape)] += 1
                return func(*operands)
            return wrapper
        with patch.object(ops, "geometric_product_forward", monitor("forward", ops.geometric_product_forward)), \
             patch.object(ops, "geometric_product_backward", monitor("backward", ops.geometric_product_backward)):
            output = call()
            sum(t.square().mean() for t in tensors(output) if t.is_floating_point() and t.numel()).backward()
            torch.cuda.synchronize()
        row.update(triton_forward_calls=calls["forward"], triton_backward_calls=calls["backward"],
                   kernel_input_shapes={str(k): v for k,v in sorted(shapes.items())})
        results.append(row)
        args.out.write_text(json.dumps(results, indent=2)+"\n")
        del model, call, output


if __name__ == "__main__":
    main()
