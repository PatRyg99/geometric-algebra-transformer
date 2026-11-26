"""Fixed-layout AB-GATr control for the runtime cost of constructing attention masks."""
import importlib
import os
from unittest.mock import patch

import torch

import network_compare as compare
from paired import digest

original_make_model = compare.make_model


def make_model(architecture, variant, width, tokens, device):
    model, data, config = original_make_model("gatr", variant, width, tokens, device)
    module = importlib.import_module(type(model).__module__)
    make_mask = module.get_attn_mask
    forward = model.forward
    mask_plan = []

    def store(*args, **kwargs):
        mask = make_mask(*args, **kwargs)
        mask_plan.append(mask)
        return mask

    with torch.no_grad(), patch.object(module, "get_attn_mask", store):
        forward(data)
    assert len(mask_plan) == 13, len(mask_plan)
    reuse = os.environ["GATR_STUDY_SIDE"] == "1"
    if reuse:
        def cached_forward(data):
            slots = iter(mask_plan)

            def reuse_mask(*args, **kwargs):
                return next(slots)

            with patch.object(module, "get_attn_mask", reuse_mask):
                result = forward(data)
            assert next(slots, None) is None
            return result

        # Validate complete gradient accumulation before the timed diagnostic.
        torch.use_deterministic_algorithms(True)
        def evaluate(run):
            result = compare.task_outputs(run(data))
            sum(t.square().mean() for t in result).backward()
            fingerprint = digest((result, [p.grad for p in model.parameters()]))
            model.zero_grad(set_to_none=True)
            return fingerprint
        try:
            fingerprint = evaluate(forward)
            assert fingerprint == evaluate(cached_forward)
        finally:
            torch.use_deterministic_algorithms(False)
        model.forward = cached_forward
    config.update(mask_calls=len(mask_plan), reuse_mask=reuse)
    return model, data, config


if __name__ == "__main__":
    compare.make_model = make_model
    compare.cli(compare.worker)
