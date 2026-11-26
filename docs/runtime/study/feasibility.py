"""Measure experimental operators against the pinned eager oracle at every width."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import torch

from candidates import product, structured_linear


def differences(x, y):
    bit_type = {2: torch.int16, 4: torch.int32, 8: torch.int64}[x.element_size()]
    return dict(unequal_bits=(x.contiguous().view(bit_type) != y.contiguous().view(bit_type)).sum().item(),
                elements=x.numel(), max_absolute=(x-y).abs().nan_to_num().max().item())


def check_and_measure(name, native, candidate, inputs, width, repeats=11):
    outputs = [fn(*inputs) for fn in (native, candidate)]
    cotangent = torch.randn_like(outputs[0])
    grads = [torch.autograd.grad(out, inputs, cotangent) for out in outputs]
    evidence = dict(output=differences(*outputs), gradients=[differences(a,b) for a,b in zip(*grads)])
    samples = {}
    for training in (False, True):
        def call(fn):
            if training:
                out = fn(*inputs)
                torch.autograd.grad(out, inputs, cotangent)
            else:
                with torch.no_grad():
                    fn(*inputs)
        for fn in (native, candidate):
            call(fn)
            call(fn)
        torch.cuda.synchronize()
        pairs = []
        for i in range(repeats):
            pair = [None, None]
            for j in ((0,1) if i % 2 == 0 else (1,0)):
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                begin = time.perf_counter()
                for _ in range(3):
                    call((native,candidate)[j])
                torch.cuda.synchronize()
                pair[j] = dict(ms=(time.perf_counter()-begin)*1000/3,
                               peak_bytes=torch.cuda.max_memory_allocated()-base)
            pairs.append(pair)
        samples["train" if training else "forward"] = pairs
    print(name, width, evidence["output"], flush=True)
    return dict(case=name, width=width, scalars=4*width, **evidence, samples=samples)


def scan(args):
    sys.path.insert(0, str(args.checkout.resolve()))
    import gatr
    from gatr.primitives.bilinear import geometric_product, outer_product
    from gatr.primitives.dual import equivariant_join
    from gatr.primitives.linear import equi_linear
    import gatr.primitives.attention as attn
    from gatr.utils.einsum import enable_cached_einsum

    assert Path(gatr.__file__).resolve().parent.parent == args.checkout.resolve()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    results = []
    def save(result):
        results.append(result)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=2) + "\n")
    def rand(*dims):
        return torch.randn(dims, device=device, requires_grad=True)

    for width in (8,16,32):
        torch.manual_seed(773 + width)
        if args.group == "products":
            x, y, ref = rand(1,1024,width,16), rand(1,1024,width,16), rand(1,1,1,16)
            blades = torch.eye(16, device=device)
            for key, op in (("gp", geometric_product), ("outer", outer_product), ("join", equivariant_join)):
                if key == "join":
                    def candidate(x,y,r):
                        return product(x,y,"join") * r[..., [14]]
                    inputs = (x, y, ref)
                    fixture = (blades[:,None], blades[None,:], torch.ones(16,device=device))
                else:
                    def candidate(x,y,kind=key):
                        return product(x,y,kind)
                    inputs = (x,y)
                    fixture = (blades[:,None], blades[None,:])
                result = check_and_measure(key, op, candidate, inputs, width)
                result["blade_pairs_unequal_numerically"] = (op(*fixture) != candidate(*fixture)).any(-1).sum().item()
                huge = torch.full((1,16), 1e30, device=device)
                special = (huge,huge,*fixture[2:])
                result["overflow_nan_mask_differences"] = (op(*special).isnan()!=candidate(*special).isnan()).sum().item()
                save(result)
        elif args.group == "linear":
            x, w = rand(1,1024,width,16), rand(width,width,9)
            result = check_and_measure("linear", equi_linear, structured_linear, (x,w), width)
            coeff = torch.eye(9, device=device).view(9,1,9)
            blades = torch.eye(16, device=device).view(16,1,16)
            result["basis_mismatches"] = (equi_linear(blades, coeff) != structured_linear(blades, coeff)).sum().item()
            save(result)
        elif args.group == "kingdon":
            from kingdon import Algebra
            alg = Algebra(3,0,1)
            def kingdon_product(x,y):
                a = alg.multivector(values=x.movedim(-1,0))
                b = alg.multivector(values=y.movedim(-1,0))
                return torch.stack(tuple((a*b).values()), -1)
            save(check_and_measure("kingdon_gp", geometric_product, kingdon_product,
                                   (rand(1,1024,width,16),rand(1,1024,width,16)),width))
        else:
            from xformers.ops.fmha import BlockDiagonalMask
            h = width//2
            xs = tuple(rand(1,n,1024,h,16) for n in (4,1,1)) + tuple(rand(1,n,1024,4*h) for n in (4,1,1))
            mask = BlockDiagonalMask.from_seqlens([256,768],device=device)
            def geometric(inputs, mask):
                return attn.geometric_attention(*inputs, attn._lin_square_normalizer, attn_mask=mask)
            for label, bias in (("sdpa",None),("xformers",mask)):
                # Keep the graph break for xFormers. Test full graph capture on the tensor path.
                def eager(*inputs):
                    a,b = geometric(inputs,bias)
                    return torch.cat((a.flatten(-2), b), -1)
                orig = attn._sdpa_graph_breaking
                enable_cached_einsum(False)
                eager(*xs)
                if bias is None:
                    attn._sdpa_graph_breaking = orig.__wrapped__
                try:
                    compiled = torch.compile(eager, fullgraph=bias is None, dynamic=False)
                    ts = time.perf_counter()
                    compiled(*xs)
                    torch.cuda.synchronize()
                    cold_ms = (time.perf_counter()-ts)*1000
                    result = check_and_measure("compile_"+label, eager, compiled, xs, width, repeats=7)
                    result["first_compiled_forward_ms"] = cold_ms
                    save(result)
                except Exception as exc:
                    save(dict(case="compile_"+label,width=width,error=str(exc)[-2400:]))
                finally:
                    attn._sdpa_graph_breaking = orig
                    torch._dynamo.reset()
                    enable_cached_einsum(True)
            save(dict(case="native_varlen",width=width, torch=torch.__version__,
                      capability=torch.cuda.get_device_capability(device),
                      available=importlib.util.find_spec("torch.nn.attention.varlen") is not None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=["products","linear","compile","kingdon"])
    parser.add_argument("--checkout", required=True, type=Path)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--out", required=True, type=Path)
    scan(parser.parse_args())
