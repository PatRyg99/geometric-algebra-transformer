"""Run paired full-model tests of the fused projection, attention, and routing candidates."""
import projection_network
from paired import cli


def instrument(stack, mode):
    if mode == "routes":
        from unittest.mock import patch

        from src.vascul_aid.models.architectures import abgatr

        stack.enter_context(patch.object(abgatr, "_REUSE_ATTENTION_ROUTES", True))
    if mode == "decoder_routes":
        from unittest.mock import patch

        import torch
        from src.vascul_aid.models.architectures.abgatr import ABGATr

        reference = ABGATr._anchor_attention

        def decoded(self, blocks, data, multivectors, scalars, multivectors_qk,
                    reference_mv, freqs, joined_index, joined_mask):
            if multivectors.is_cuda and not torch.compiler.is_compiling():
                joined_mask = torch.arange(data.anchors_index.numel(), device=multivectors.device)
            return reference(
                self, blocks, data, multivectors, scalars, multivectors_qk, reference_mv,
                freqs, joined_index, joined_mask,
            )

        stack.enter_context(patch.object(ABGATr, "_anchor_attention", decoded))
    if mode == "baseline":
        return
    if mode in ("linear", "fused"):
        from kernel_linear import integrate
        integrate(stack)
    if mode in ("attention_cache","attention_both"):
        from kernel_attention import cache_selectors
        cache_selectors(stack, fused=mode == "attention_both")
    if mode in ("attention", "attention_torch", "fused"):
        from kernel_attention import integrate
        integrate(stack, fused=mode != "attention_torch")
    if mode in ("routing", "fused"):
        from kernel_routing import integrate
        integrate(stack)
    if mode in ("norm_explicit", "norm_identity"):
        from kernel_norm import integrate_explicit
        integrate_explicit(stack, identity_gain=mode == "norm_identity")
    if mode == "norm_clamp":
        from kernel_norm import integrate_clamp
        integrate_clamp(stack)
    if mode in ("norm", "fused"):
        from kernel_norm import integrate
        integrate(stack)


if __name__ == "__main__":
    import os
    import sys

    if sys.argv[1:2] == ["worker"]:
        side = os.environ["GATR_STUDY_SIDE"]
        features = os.environ.get(f"GATR_STUDY_FEATURES_{side}")
        if features is not None:
            os.environ["GATR_FUSED_CUDA"] = features
    projection_network.instrument = instrument
    cli(projection_network.worker)
