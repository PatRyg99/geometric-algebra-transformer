"""Pack geometric attention features directly in xFormers' token-major layout."""
import math

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(mv, dist, scalar, dst, T:tl.constexpr, H:tl.constexpr, C:tl.constexpr, S:tl.constexpr,
          D:tl.constexpr, mh:tl.constexpr, mt:tl.constexpr, mc:tl.constexpr, mb:tl.constexpr,
          dh:tl.constexpr, dt:tl.constexpr, dc:tl.constexpr, db:tl.constexpr,
          sh:tl.constexpr, st:tl.constexpr, sf:tl.constexpr,
          SCALE:tl.constexpr, VALUE:tl.constexpr, BLOCK:tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    f = idx % D
    h = idx // D % H
    t = idx // (D * H)
    mask = t < T
    if VALUE:
        m = tl.load(mv+h*mh+t*mt+(f//16)*mc+(f%16)*mb, mask & (f<16*C), 0.)
        s = tl.load(scalar+h*sh+t*st+(f-16*C)*sf, mask & (f>=16*C) & (f<16*C+S), 0.)
        y = tl.where(f<16*C,m,s)
    else:
        k = f % 7
        blade = tl.where(k==0,0,tl.where(k<4,k+1,k+4))
        z = f-7*C
        m = tl.load(mv+h*mh+t*mt+(f//7)*mc+blade*mb, mask & (f<7*C), 0.)
        d = tl.load(dist+h*dh+t*dt+(z//5)*dc+(z%5)*db, mask & (z>=0) & (z<5*C), 0.)
        s = tl.load(scalar+h*sh+t*st+(f-12*C)*sf, mask & (f>=12*C) & (f<12*C+S), 0.)
        y = tl.where(f<7*C,m,tl.where(f<12*C,d,s))
    if SCALE != 1.0:
        y = y * SCALE
    tl.store(dst+idx,y,mask)


class Pack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mv, dist, scalar, width, scale):
        _, h,t,c,_ = mv.shape
        s = scalar.shape[-1]
        ctx.c,ctx.s,ctx.scale,ctx.value = c,s,scale,dist is None
        out = torch.empty((1,t,h,width),device=mv.device,dtype=mv.dtype)
        _pack[(triton.cdiv(out.numel(),256),)](
            mv, mv if dist is None else dist, scalar, out, t,h,c,s,width,
            *mv.stride()[1:], *((0,0,0,0) if dist is None else dist.stride()[1:]), *scalar.stride()[1:],
            scale,dist is None,256,enable_fp_fusion=False
        )
        return out.transpose(1,2)

    @staticmethod
    def backward(ctx, grad):
        from gatr.primitives.attention import _INNER_PRODUCT_WO_TRI_IDX
        c,s = ctx.c,ctx.s
        if ctx.scale != 1.0:
            grad = grad * ctx.scale
        if ctx.value:
            return grad[..., :16*c].reshape(*grad.shape[:-1],c,16), None, grad[...,16*c:16*c+s],None,None
        direct = grad[..., :7*c].reshape(*grad.shape[:-1],c,7)
        mv = direct.new_zeros((*direct.shape[:-1],16))
        mv[...,_INNER_PRODUCT_WO_TRI_IDX] = direct
        return mv,grad[...,7*c:12*c].reshape(*grad.shape[:-1],c,5),grad[...,12*c:12*c+s],None,None


def torch_pack(mv, dist, scalar, width, scale):
    from gatr.primitives.attention import _INNER_PRODUCT_WO_TRI_IDX
    m = mv.transpose(1,2)
    s = scalar.transpose(1,2)
    if dist is None:
        pieces = (m.flatten(-2),s)
    else:
        pieces = (m[...,_INNER_PRODUCT_WO_TRI_IDX].flatten(-2),dist.transpose(1,2).flatten(-2),s)
    zero = m.new_zeros(()).expand(*s.shape[:-1], width-sum(v.shape[-1] for v in pieces))
    value = torch.cat((*pieces,zero),dim=-1).transpose(1,2)
    return value if scale==1.0 else value*scale


def integrate(stack, fused=True, selector=None):
    from unittest.mock import patch
    from gatr.primitives import attention as a
    import gatr.primitives as primitives
    import gatr.layers.attention.attention as layer
    from xformers.ops import AttentionBias

    native = a.geometric_attention
    pack = PackBoth.apply if fused == "both" else (Pack.apply if fused else torch_pack)

    def geometric(qm,km,vm,qs,ks,vs,normalizer,weights=None,attn_mask=None):
        tensors=(qm,km,vm,qs,ks,vs)
        if (not (a.FORCE_XFORMERS or isinstance(attn_mask,AttentionBias))
            or not all(x.is_cuda and x.dtype==torch.float32 and x.numel() for x in tensors)
            or torch.is_autocast_enabled() or torch.compiler.is_compiling()
            or torch._C._are_functorch_transforms_active()):
            return native(*tensors,normalizer,weights,attn_mask)
        bh=qm.shape[:-3]
        qm,km,vm=(a.to_nd(x,5) for x in (qm,km,vm))
        qs,ks,vs=(a.to_nd(x,4) for x in (qs,ks,vs))
        c = qm.shape[-2]
        cv = vm.shape[-2]
        if (any(x.shape[0] != 1 for x in (qm,km,vm,qs,ks,vs)) or km.shape[-2] != c
            or qs.shape[-1] != ks.shape[-1]
            or any(x.shape[:3]!=y.shape[:3] for x,y in [(qm,qs),(km,ks),(vm,vs)])):
            return native(*tensors,normalizer,weights,attn_mask)
        ix = a._TRIVECTOR_IDX if torch.is_grad_enabled() else slice(11,15)
        if selector is not None and isinstance(ix, list):
            ix = selector(qm.device,tuple(ix))
        qtri,ktri=qm[...,ix],km[...,ix]
        bq,bk=a._build_dist_basis(qtri.device,qtri.dtype)
        qd=a._build_dist_vec(qtri,bq,normalizer)
        kd=a._build_dist_vec(ktri,bk,normalizer)
        if weights is not None:
            qd=qd*weights[...,None].to(qd.dtype)
        qk=12*c+qs.shape[-1]
        v=16*cv+vs.shape[-1]
        size=8*math.ceil(max(qk,v)/8)
        q=pack(qm,qd,qs,size,1.0)
        k=pack(km,kd,ks,size,math.sqrt(size/qk))
        packed_v=pack(vm,None,vs,size,1.0)
        _,_,out=a._sdpa_graph_breaking(q,k,packed_v,attn_mask)
        mv=out[...,:16*cv].unflatten(-1,(cv,16))
        s=out[...,16*cv:v]
        return mv.view(*bh,*mv.shape[-3:]),s.view(*bh,*s.shape[-2:])

    for module in (a,primitives,layer):
        stack.enter_context(patch.object(module,"geometric_attention",geometric))


@triton.jit
def _unpack(grad, mv, dist, scalar, T:tl.constexpr, H:tl.constexpr, C:tl.constexpr, S:tl.constexpr,
            gh:tl.constexpr, gt:tl.constexpr, gf:tl.constexpr, SCALE:tl.constexpr, BLOCK:tl.constexpr):
    rank = tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    f = rank % (21*C+S)
    t = rank // (21*C+S) % T
    h = rank // ((21*C+S)*T)
    blade = f % 16
    direct = (blade==0)|((blade>=2)&(blade<=4))|((blade>=8)&(blade<=10))
    dense_idx = tl.where(blade==0,0,tl.where(blade<8,blade-1,blade-4)) + (f//16)*7
    gidx = tl.where(f<16*C,dense_idx,f-9*C)
    active=(h<H)&((f>=16*C)|direct)
    values=tl.load(grad+h*gh+t*gt+gidx*gf,active,0.)
    if SCALE != 1.0:
        values=values*SCALE
    # The indexed scatter starts from zero in the original IndexBackward.
    mv_grad=values+0.0
    token=h*T+t
    tl.store(mv+token*16*C+f,mv_grad,(h<H)&(f<16*C))
    tl.store(dist+token*5*C+(f-16*C),values,(h<H)&(f>=16*C)&(f<21*C))
    tl.store(scalar+token*S+(f-21*C),values,(h<H)&(f>=21*C))


class PackBoth(Pack):
    @staticmethod
    def backward(ctx, grad):
        if ctx.value or torch.is_grad_enabled():
            return Pack.backward(ctx,grad)
        _,h,t,_=grad.shape
        c,s=ctx.c,ctx.s
        mv=grad.new_empty((1,h,t,c,16))
        dist=grad.new_empty((1,h,t,c,5))
        scalar=grad.new_empty((1,h,t,s))
        _unpack[(triton.cdiv(h*t*(21*c+s),256),)](
            grad,mv,dist,scalar,t,h,c,s,*grad.stride()[1:],ctx.scale,256,enable_fp_fusion=False
        )
        return mv,dist,scalar,None,None


def cache_selectors(stack, fused=False):
    """Reuse device-local integer selectors at identical advanced-index boundaries."""
    import inspect
    import textwrap
    from unittest.mock import patch

    import gatr.layers.attention.attention as layer
    import gatr.primitives as primitives
    from gatr.primitives import attention as a
    from gatr.utils.einsum import gatr_cache

    @gatr_cache
    def selector(device, ids):
        with torch.inference_mode(False):
            return torch.tensor(ids,device=device,dtype=torch.long)

    namespace = a.__dict__
    stack.enter_context(patch.dict(namespace,{"_attention_selector":selector}))
    def rewrite(func, replacements):
        source = textwrap.dedent(inspect.getsource(func))
        for old,new in replacements:
            assert old in source
            source=source.replace(old,new)
        local={}
        exec(compile(source,"kernel_attention_indices","exec"),namespace,local)
        return local[func.__name__]

    dist = rewrite(a._build_dist_vec, [("[..., [3]]","[..., _attention_selector(tri.device, (3,))]")])
    stack.enter_context(patch.object(a,"_build_dist_vec",dist))
    if fused:
        integrate(stack,fused="both",selector=selector)
        return
    func = rewrite(a.geometric_attention, [
        ("_TRIVECTOR_IDX if torch.is_grad_enabled()", "_attention_selector(q_mv.device, tuple(_TRIVECTOR_IDX)) if torch.is_grad_enabled()"),
        ("q_mv[..., _INNER_PRODUCT_WO_TRI_IDX]", "q_mv[..., _attention_selector(q_mv.device, tuple(_INNER_PRODUCT_WO_TRI_IDX))]"),
        ("k_mv[..., _INNER_PRODUCT_WO_TRI_IDX]", "k_mv[..., _attention_selector(k_mv.device, tuple(_INNER_PRODUCT_WO_TRI_IDX))]"),
    ])
    for module in (a,primitives,layer):
        stack.enter_context(patch.object(module,"geometric_attention",func))
