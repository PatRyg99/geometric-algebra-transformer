"""Evaluate the sparse five-feature distance map without its dense einsum."""
import torch


def integrate(stack):
    from unittest.mock import patch
    from gatr.primitives import attention

    native=attention._build_dist_vec

    def direct(tri,basis,normalizer):
        pair=attention._build_dist_basis(tri.device,tri.dtype)
        if basis is not pair[0] and basis is not pair[1]:
            return native(tri,basis,normalizer)
        normalized=tri*normalizer(attention._select_components(tri,[3]))
        xyz=normalized[...,:3]
        w=normalized[...,3:]
        squares=xyz.square().sum(-1,keepdim=True)
        if basis is pair[0]:
            return torch.cat((squares,w.square(),xyz*w),-1)
        return torch.cat((-w.square(),-squares,2.*xyz*w),-1)

    stack.enter_context(patch.object(attention,"_build_dist_vec",direct))
