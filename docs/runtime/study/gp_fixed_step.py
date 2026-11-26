"""Diagnostic only: replay the exact 20 product outputs and input VJPs of one fixed step."""
from collections import deque
import os
from unittest.mock import patch

import torch

import paired

make_model = paired.make_case


def make_case(name, width, tokens, device):
    from gatr.layers.mlp import geometric_bilinears

    if name != "abgatr-train":
        raise ValueError("Fixed-step replay requires the AB-GATr training case")
    live_comp, model = make_model(name, width, tokens, device)
    model.train()
    torch.use_deterministic_algorithms(True)
    gp = geometric_bilinears.geometric_product
    products = []
    adjoints = {}

    def capture(x, y):
        out = gp(x, y)
        index = len(products)
        products.append((x, y, out))
        def save_cotangent(dy):
            adjoints[index] = dy.detach()
        out.register_hook(save_cotangent)
        return out

    with patch.object(geometric_bilinears, "geometric_product", capture):
        outputs = live_comp()
    sum(t.square().mean() for t in paired.tensors(outputs) if t.is_floating_point() and t.numel()).backward(retain_graph=True)
    assert len(products) == len(adjoints) == 20
    records = []
    for i,(x,y,out) in enumerate(products):
        # Keep operand layout and use the VJP from this exact loss.
        dx,dy = torch.autograd.grad(out, (x,y), adjoints[i])
        records.append((out.detach(), dx.detach(), dy.detach()))
    model.zero_grad(set_to_none=True)

    class CachedProduct(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, y, record):
            value,ctx.dx,ctx.dy = record
            return value

        @staticmethod
        def backward(ctx, upstream):
            return ctx.dx, ctx.dy, None

    replay = os.environ["GATR_STUDY_SIDE"] == "1"
    def fixed_step():
        torch.use_deterministic_algorithms(True)
        remaining = deque(records)
        def product(x, y):
            record = remaining.popleft()
            if replay:
                return CachedProduct.apply(x, y, record)
            return gp(x, y)
        with patch.object(geometric_bilinears, "geometric_product", product):
            result = live_comp()
        assert not remaining
        return result
    return fixed_step, model


if __name__ == "__main__":
    paired.make_case = make_case
    paired.cli(paired.worker)
