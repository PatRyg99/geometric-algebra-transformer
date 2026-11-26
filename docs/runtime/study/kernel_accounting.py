"""Count arithmetic changes from scoped weight preparation and inference normalization."""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from network_compare import make_model, setup_device, task_outputs
from paired import WIDTHS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    setup_device(args.checkout.resolve(), device)
    import gatr.layers.layer_norm as layer_norm
    from gatr.primitives import attention
    from gatr.primitives.linear import _PREPARED_WEIGHTS, prepared_equi_linear

    rows = []
    for width in WIDTHS:
        model, data, _ = make_model("gatr", "config", width, 1024, device)
        model.eval()
        original = layer_norm.equi_layer_norm
        eligible = []
        packed_key_widths = []

        def tracked(x, channel_dim=-2, gain=1., epsilon=.01):
            if x.is_contiguous() and x.dtype == torch.float32 and type(gain) is float and gain == 1.0:
                eligible.append(x.numel())
            return original(x, channel_dim, gain, epsilon)

        select_pack = attention._use_fused_attention_pack

        def track_pack(q_mv, k_mv, v_mv, q_s, k_s, v_s, q_dist, k_dist, attn_mask):
            use = select_pack(q_mv, k_mv, v_mv, q_s, k_s, v_s, q_dist, k_dist, attn_mask)
            if use:
                current = 12 * q_mv.shape[-2] + q_s.shape[-1]
                value = 16 * v_mv.shape[-2] + v_s.shape[-1]
                padded = 8 * -(-max(current, value) // 8)
                packed_key_widths.append((current, padded))
            return use

        with torch.no_grad(), prepared_equi_linear(model):
            weights = list(_PREPARED_WEIGHTS.get().values())
            # Each dense expansion uses BMM [Cout*Cin, 9] by [9, 256].
            packing_flops = sum(2 * param.numel() * 256 for param, _, _ in weights)
            resident_bytes = sum(t.numel() * t.element_size() for _, t, _ in weights)
            with (
                patch.object(layer_norm, "equi_layer_norm", tracked),
                patch.object(attention, "_use_fused_attention_pack", track_pack),
            ):
                task_outputs(model(data))
        rows.append(dict(width=width, scalars=4*width, prepared_layers=len(weights),
                         prepared_weight_flops=packing_flops, prepared_weight_bytes=resident_bytes,
                         eligible_norm_calls=len(eligible), norm_gain_flops=sum(eligible),
                         attention_algorithm_flops_saved=0,
                         fused_attention_pack_calls=len(packed_key_widths),
                         unit_scale_key_calls=sum(a == b for a, b in packed_key_widths),
                         routing_float_flops_saved=0))
    args.out.write_text(json.dumps(rows, indent=2)+"\n")


if __name__ == "__main__":
    main()
