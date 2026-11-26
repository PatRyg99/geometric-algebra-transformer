"""Generate the packed dense weight in a single CUDA kernel for the projection experiment."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(coeff, basis_id, scale, dest, in_c:tl.constexpr, out_c:tl.constexpr,
          total:tl.constexpr, block:tl.constexpr, ordered:tl.constexpr):
    rank = tl.program_id(0)*block + tl.arange(0,block)
    j = rank // (in_c*out_c*16)
    x = rank // (out_c*16) % in_c
    y = rank // 16 % out_c
    i = rank % 16
    blade = i*16+j
    selector = tl.load(basis_id+blade,rank<total,other=0).to(tl.int32)
    factor = tl.load(scale+blade,rank<total,other=0.)
    pos = (y*in_c+x)*9
    if ordered:
        result = tl.full((block,), 0., tl.float32)
        for k in tl.static_range(9):
            value = tl.load(coeff+pos+k,rank<total,other=0.)
            multiplier = tl.where(selector == k, factor, 0.)
            result = tl.fma(value,multiplier,result)
    else:
        value = tl.load(coeff+pos+selector,rank<total,other=0.)
        # Addition with positive zero matches the dense accumulation for finite coefficients.
        result = tl.fma(value,factor,0.)
        # Retain the dense zero-product behavior for nonfinite coefficients within a channel pair.
        invalid = tl.full((block,),False,tl.int1)
        for k in tl.static_range(9):
            q = tl.load(coeff+pos+k,rank<total,other=0.)
            invalid = invalid | (tl.abs(q) == float("inf")) | (q != q)
        result = tl.where(invalid,float("nan"),result)
    tl.store(dest+rank,result,rank<total)


def pack_weight(coeffs, table, scale, ordered=False):
    out_c,in_c,_ = coeffs.shape
    packed = torch.empty(1,16*in_c,16*out_c,device=coeffs.device,dtype=coeffs.dtype)
    _pack[(triton.cdiv(packed.numel(),256),)](coeffs.contiguous(),table,scale,packed,in_c,out_c,
                                             packed.numel(),256,ordered,enable_fp_fusion=False)
    return packed
