"""Isolate grad-enabled forward and backward, synchronising outside each timed interval."""

import contextlib
import gc
import json
import os
from pathlib import Path
import sys
import time

import torch

from paired import ROOT, cli, digest, make_case, tensors


def setup(case, width, tokens, device):
    from gatr.primitives.attention import geometric_attention, _lin_square_normalizer
    from gatr.primitives.bilinear import geometric_product, outer_product
    from gatr.primitives.dual import equivariant_join
    from gatr.primitives.linear import equi_linear
    from gatr.primitives.normalization import equi_layer_norm

    if case in ("abgatr","gatr"):
        operation, model = make_case(case, width, tokens, device)
        model.train()
        return operation, tuple(model.parameters()), model

    side = os.environ["GATR_STUDY_SIDE"] == "1"
    torch.manual_seed(width + 6017)
    def leaf(*shape):
        return torch.randn(shape, device=device, requires_grad=True)

    if case == "library-gp":
        x, y = (leaf(tokens, width, 16) for _ in range(2))
        return lambda: geometric_product(x, y), (x, y), None

    x = leaf(1,tokens,width,16)
    if case == "norm":
        return lambda: equi_layer_norm(x), (x,), None
    if case == "linear":
        from candidates import structured_linear
        w = leaf(width,width,9)
        fn = structured_linear if side else equi_linear
        return lambda: fn(x,w), (x,w), None
    if case in ("gp","outer","join","kingdon"):
        from candidates import product
        y = leaf(1,tokens,width,16)
        if case == "join":
            ref = leaf(1,1,1,16)
            fn = (lambda: product(x,y,"join") * ref[..., [14]]) if side else (lambda: equivariant_join(x,y,ref))
            return fn, (x,y,ref), None
        if case == "kingdon" and side:
            from kingdon import Algebra
            algebra = Algebra(3,0,1)
            def fn():
                a, b = (algebra.multivector(values=t.movedim(-1,0)) for t in (x,y))
                return torch.stack(tuple((a*b).values()), -1)
        elif case != "kingdon" and side:
            fn = lambda: product(x,y,case)
        else:
            op = outer_product if case == "outer" else geometric_product
            fn = lambda: op(x,y)
        return fn, (x,y), None

    heads = (4,1,1)
    c = width // 2
    args = tuple(leaf(1,h,tokens,c,16) for h in heads) + tuple(leaf(1,h,tokens,4*c) for h in heads)
    weights = leaf(4,1,c)
    mask = None
    if case.startswith("compile"):
        import gatr.primitives.attention as attention
        from gatr.utils.einsum import enable_cached_einsum
        from xformers.ops.fmha import BlockDiagonalMask
        enable_cached_einsum(False)
        if case == "compile_xformers":
            mask = BlockDiagonalMask.from_seqlens([tokens//4, tokens-tokens//4],device=device)
        elif side:
            attention._sdpa_graph_breaking = attention._sdpa_graph_breaking.__wrapped__
    def operation(*inputs):
        return geometric_attention(*inputs[:-1], _lin_square_normalizer, inputs[-1], mask)
    if side and case.startswith("compile"):
        operation = torch.compile(operation, fullgraph=mask is None, dynamic=False)
    return lambda: operation(*args,weights), (*args,weights), None


def worker(checkout, device_name):
    sys.path[:0] = [str(checkout), str(ROOT), str(ROOT / "src")]
    import gatr
    assert Path(gatr.__file__).resolve().parent.parent == checkout
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    operation = model = variables = seeds = None
    stream = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for line in sys.stdin:
            req = json.loads(line)
            if req["cmd"] == "setup":
                name, phase = req["case"].rsplit("-",1)
                operation = model = variables = seeds = None
                gc.collect()
                torch.cuda.empty_cache()
                # Reset the optional graph-capture override between independently compiled cases.
                import gatr.primitives.attention as attn
                if "original_dispatch" not in locals():
                    original_dispatch = attn._sdpa_graph_breaking
                attn._sdpa_graph_breaking = original_dispatch
                if name.startswith("compile"):
                    torch._dynamo.reset()
                operation, variables, model = setup(name,req["width"],req["tokens"],device)
                torch.use_deterministic_algorithms(name in ("abgatr", "gatr"))
                outputs = tuple(t for t in tensors(operation()) if t.requires_grad)
                # Fixed upstream adjoints remove construction of an arbitrary loss from both timings.
                seeds = tuple(torch.ones_like(t) for t in outputs)
                gradients = torch.autograd.grad(outputs,variables,seeds,allow_unused=True)
                reply = dict(output=digest(outputs), gradients=digest(gradients),
                             weights=digest(model.state_dict()) if model else None)
                del outputs, gradients
                if name in ("abgatr", "gatr"):
                    outputs = tuple(t for t in tensors(operation()) if t.requires_grad)
                    gradients = torch.autograd.grad(outputs,variables,seeds,allow_unused=True)
                    reply.update(repeat_output=digest(outputs), repeat_gradients=digest(gradients))
                    del outputs, gradients
                torch.use_deterministic_algorithms(False)
                for _ in range(2):
                    outputs = tuple(t for t in tensors(operation()) if t.requires_grad)
                    torch.autograd.grad(outputs,variables,seeds,allow_unused=True)
                    del outputs
                torch.cuda.synchronize()
            else:
                records = []
                for _ in range(req["calls"]):
                    base = torch.cuda.memory_allocated()
                    if phase == "backward":
                        outputs = tuple(t for t in tensors(operation()) if t.requires_grad)
                    torch.cuda.synchronize()
                    at_start = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    begin = time.perf_counter_ns()
                    if phase == "backward":
                        value = torch.autograd.grad(outputs,variables,seeds,allow_unused=True)
                    else:
                        value = operation()
                    torch.cuda.synchronize()
                    records.append(((time.perf_counter_ns()-begin)/1e6, torch.cuda.max_memory_allocated()-at_start,
                                    at_start-base))
                    del value
                    if phase == "backward":
                        del outputs
                reply = dict(ms=sum(r[0] for r in records)/len(records),
                             peak_bytes=max(r[1] for r in records), retained_graph_bytes=max(r[2] for r in records))
            print(json.dumps(reply),file=stream,flush=True)


if __name__ == "__main__":
    cli(worker)
