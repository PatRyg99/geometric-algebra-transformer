"""Reuse the existing ordered anchor indices for all shared cross-attention inputs."""
import torch


def integrate(stack):
    from unittest.mock import patch
    from xformers.ops.fmha import BlockDiagonalMask
    from src.vascul_aid.models.architectures import abgatr

    native = abgatr.ABGATr._shared_attention

    def shared(self, multivectors, scalars, cat_kwargs, domain_kwargs, surface_kwargs):
        if torch.compiler.is_compiling() or not self.shared_blocks:
            return native(self,multivectors,scalars,cat_kwargs,domain_kwargs,surface_kwargs)
        dmask,smask=domain_kwargs["joined_mask"],surface_kwargs["joined_mask"]
        d=(~dmask).nonzero().flatten()
        s=(~smask).nonzero().flatten()
        if not d.numel() or not s.numel():
            return native(self,multivectors,scalars,cat_kwargs,domain_kwargs,surface_kwargs)
        lengths=[dmask.numel(),smask.numel()]
        surface=s+dmask.numel()
        anchors=torch.cat((d,surface))
        cross=torch.cat((surface,d))
        self_mask=BlockDiagonalMask.from_seqlens(lengths,[d.numel(),s.numel()],device=multivectors.device)
        cross_mask=BlockDiagonalMask.from_seqlens(lengths,[s.numel(),d.numel()],device=multivectors.device)
        extra=cat_kwargs["qk_mv"]
        freqs=cat_kwargs["freqs"]
        key_extra,key_freqs=extra[cross],freqs[cross]
        for block in self.shared_blocks:
            if isinstance(block,abgatr.CrossAttentionBlock):
                multivectors,scalars,aux=block(
                    multivectors_kv=multivectors[cross],multivectors_q=multivectors,
                    scalars_kv=scalars[cross],scalars_q=scalars,
                    additional_k_features_mv=key_extra,additional_q_features_mv=extra,
                    freqs_k=key_freqs,freqs_q=freqs,reference_mv=cat_kwargs["reference_mv"],
                    attention_mask=cross_mask,surface_mask=cat_kwargs["split"])
            else:
                multivectors,scalars,aux=block(
                    multivectors=multivectors,scalars=scalars,joined_mask=anchors,
                    additional_features_mv=extra,freqs=freqs,reference_mv=cat_kwargs["reference_mv"],
                    attention_mask=self_mask,surface_mask=cat_kwargs["split"])
        return multivectors,scalars,aux

    stack.enter_context(patch.object(abgatr.ABGATr,"_shared_attention",shared))
