"""Precompute per-forward integer routes and the two shared packed masks."""
import inspect
import textwrap

import torch


def integrate(stack):
    from unittest.mock import patch
    from src.vascul_aid.models.architectures import abgatr as a
    from src.vascul_aid.models.nn.geometric_algebra.anchor_attention.anchor_attention import AnchorAttention
    from xformers.ops.fmha import BlockDiagonalMask

    original=a.ABGATr._shared_attention

    def shared(self,multivectors,scalars,cat_kwargs,domain_kwargs,surface_kwargs):
        if not self.shared_blocks or torch.compiler.is_compiling():
            return original(self,multivectors,scalars,cat_kwargs,domain_kwargs,surface_kwargs)
        dmask,smask=domain_kwargs["joined_mask"],surface_kwargs["joined_mask"]
        d=(~dmask).nonzero().flatten()
        s=(~smask).nonzero().flatten()
        if not d.numel() or not s.numel():
            return original(self,multivectors,scalars,cat_kwargs,domain_kwargs,surface_kwargs)
        target=[dmask.numel(),smask.numel()]
        device=multivectors.device
        self_bias=BlockDiagonalMask.from_seqlens(target,[d.numel(),s.numel()],device=device)
        cross_bias=BlockDiagonalMask.from_seqlens(target,[s.numel(),d.numel()],device=device)
        s=s+dmask.numel()
        anchor=torch.cat((d,s))
        cross=torch.cat((s,d))
        mv_extra=cat_kwargs["qk_mv"]
        freqs=cat_kwargs["freqs"]
        cross_extra,cross_freqs=mv_extra[cross],freqs[cross]
        for block in self.shared_blocks:
            if isinstance(block,a.CrossAttentionBlock):
                multivectors,scalars,aux=block(
                    multivectors_kv=multivectors[cross],multivectors_q=multivectors,
                    scalars_kv=scalars[cross],scalars_q=scalars,
                    additional_k_features_mv=cross_extra,additional_q_features_mv=mv_extra,
                    freqs_k=cross_freqs,freqs_q=freqs,reference_mv=cat_kwargs["reference_mv"],
                    attention_mask=cross_bias,surface_mask=cat_kwargs["split"])
            else:
                multivectors,scalars,aux=block(
                    multivectors=multivectors,scalars=scalars,joined_mask=anchor,
                    additional_features_mv=mv_extra,freqs=freqs,
                    reference_mv=cat_kwargs["reference_mv"],attention_mask=self_bias,
                    surface_mask=cat_kwargs["split"])
        return multivectors,scalars,aux

    # Keep all attention math identical by replacing only the internal indexing expression.
    forward=AnchorAttention.forward
    source=textwrap.dedent(inspect.getsource(forward))
    needle="        # Extract anchors"
    # inspect strips the class indentation.
    needle="    # Extract anchors"
    assert needle in source and source.count("[~joined_mask]")==4
    source=source.replace(needle,needle+"\n    selection = joined_mask if joined_mask.dtype == torch.long else (~joined_mask).nonzero().flatten()")
    source=source.replace("[~joined_mask]","[selection]")
    namespace=dict(forward.__globals__)
    exec(compile(source,"kernel_routing_anchor","exec"),namespace)
    stack.enter_context(patch.object(AnchorAttention,"forward",namespace["forward"]))
    stack.enter_context(patch.object(a.ABGATr,"_shared_attention",shared))
