"""Paired native/candidate CUDA study, using pristine imports in two resident workers."""

import argparse
import contextlib
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(os.environ.get("VASCUL_AID_ROOT", Path(__file__).resolve().parents[3])).resolve()
WIDTHS = (8, 16, 32)


def tensors(value):
    import torch

    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, dict):
        for key in sorted(value):
            yield from tensors(value[key])
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from tensors(item)


def digest(value):
    import torch

    result = hashlib.sha256()
    for t in tensors(value):
        result.update(str((t.shape, t.dtype)).encode())
        result.update(t.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return result.hexdigest()


def make_case(name, width, tokens, device):
    import torch
    from gatr import GATr, MLPConfig, SelfAttentionConfig
    from gatr.primitives.attention import geometric_attention, _lin_square_normalizer
    from gatr.primitives.dual import _compute_efficient_join
    from gatr.primitives.normalization import equi_layer_norm

    torch.manual_seed(6017 + width)
    def rand(*shape):
        return torch.randn(shape, device=device)

    if name == "join-cold":
        def build_table():
            _compute_efficient_join.clear()
            return _compute_efficient_join(device, torch.float32)
        return build_table, None
    if name == "norm":
        x = rand(1, tokens, width, 16)
        return lambda: equi_layer_norm(x), None
    if name == "attention":
        h = width // 2
        q, k, v = [rand(1, heads, tokens, h, 16) for heads in (4, 1, 1)]
        qs, ks, vs = [rand(1, heads, tokens, 4 * h) for heads in (4, 1, 1)]
        w = rand(4, 1, h).exp()
        return lambda: geometric_attention(q, k, v, qs, ks, vs, _lin_square_normalizer, w), None
    if name.startswith("gatr"):
        model = GATr(1, 1, width, 4, 4, 4 * width, SelfAttentionConfig(num_heads=4),
                     MLPConfig(), num_blocks=1).to(device)
        x, s = rand(1, tokens, 1, 16), rand(1, tokens, 4)
        return lambda: model(x, s), model

    from src.vascul_aid.models.architectures.abgatr import ABGATr

    model = ABGATr(2, 2, 2, 3, d_model=width, num_attn_heads=4, blocks="scscscscs",
                   num_boundary_blocks=2, num_domain_blocks=2, dropout_probability=0.,
                   pooling_mode="message_passing").to(device)
    def branch(n, scalars):
        indices = torch.arange(n, device=device)
        anchors = indices[::4]
        return dict(pos=rand(n, 3), x_vecs=rand(n, 1, 3), x=torch.rand(n, scalars, device=device),
                    batch=torch.zeros_like(indices), anchors_index=anchors,
                    query_index=indices[indices % 4 != 0], scale0_sampling_index=anchors,
                    scale0_pool_source=indices, scale0_pool_target=indices // 4)
    data = dict(geometry=branch(tokens // 2, 2), domain=branch(tokens, 3), flow={})
    if name == "abgatr-cold":
        def cold_forward():
            _compute_efficient_join.clear()
            return model(data)
        return cold_forward, model
    return lambda: model(data), model


def worker(checkout, device_name):
    sys.path[:0] = [str(checkout), str(ROOT), str(ROOT / "src")]
    import torch
    import gatr
    import xformers

    if Path(gatr.__file__).resolve().parent.parent != checkout:
        raise RuntimeError(f"Unexpected GATr from {gatr.__file__}")
    device = torch.device(device_name)
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    operation = model = None
    def run():
        if training:
            out = operation()
            loss = sum(t.square().mean() for t in tensors(out) if t.is_floating_point() and t.numel())
            loss.backward()
            return out
        with torch.no_grad():
            return operation()

    stream = sys.stdout
    with contextlib.redirect_stdout(sys.stderr):
        for line in sys.stdin:
            request = json.loads(line)
            if request["cmd"] == "setup":
                operation = model = None
                gc.collect()
                torch.cuda.empty_cache()
                name = request["case"]
                training = name.endswith("-train")
                operation, model = make_case(name, request["width"], request["tokens"], device)
                if model is not None:
                    model.train(training)
                # Initialisation outside inference_mode is also required by the native caches.
                if name.startswith("abgatr"):
                    torch.use_deterministic_algorithms(True)
                out = run()
                evidence = dict(output=digest(out), weights=digest(model.state_dict()) if model else None)
                if training:
                    evidence["gradients"] = digest([p.grad for p in model.parameters()])
                    model.zero_grad(set_to_none=True)
                del out
                if name.startswith("abgatr"):
                    check = run()
                    evidence["repeat_output"] = digest(check)
                    if training:
                        evidence["repeat_gradients"] = digest([p.grad for p in model.parameters()])
                        model.zero_grad(set_to_none=True)
                    del check
                    torch.use_deterministic_algorithms(False)
                for _ in range(2):
                    run()
                    if training:
                        model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                reply = dict(**evidence, torch=torch.__version__, xformers=xformers.__version__,
                             gpu=torch.cuda.get_device_name(device), source=str(gatr.__file__))
            else:
                torch.cuda.synchronize()
                if name in ("join-cold", "abgatr-cold"):
                    from gatr.primitives.dual import _compute_efficient_join
                    _compute_efficient_join.clear()
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter_ns()
                for _ in range(request["calls"]):
                    run()
                    if training:
                        model.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                reply = dict(ms=(time.perf_counter_ns()-start)/1e6/request["calls"],
                             peak_bytes=torch.cuda.max_memory_allocated()-base,
                             reserved_bytes=torch.cuda.max_memory_reserved())
            print(json.dumps(reply), file=stream, flush=True)


def pair(args):
    procs = []
    def ask(index, request):
        p = procs[index]
        p.stdin.write(json.dumps(request) + "\n")
        p.stdin.flush()
        line = p.stdout.readline()
        if not line:
            raise RuntimeError(f"Worker {index} exited with code {p.poll()}")
        return json.loads(line)

    results = []
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        for index, directory in enumerate((args.baseline, args.candidate)):
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUBLAS_WORKSPACE_CONFIG=":4096:8",
                       GATR_STUDY_SIDE=str(index))
            p = subprocess.Popen([sys.executable, sys.argv[0], "worker", str(directory.resolve()), args.device],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
            procs.append(p)
        for width in WIDTHS:
            for case in args.cases.split(","):
                setup = dict(cmd="setup", width=width, case=case, tokens=args.tokens)
                configs = [ask(i, setup) for i in range(2)]
                pairs = []
                for repeat in range(args.repeats):
                    row = [None, None]
                    for i in ((0, 1) if repeat % 2 == 0 else (1, 0)):
                        row[i] = ask(i, dict(cmd="measure", calls=1 if case == "join-cold" else args.calls))
                    pairs.append(row)
                result = dict(width=width, scalars=4*width, case=case, tokens=args.tokens,
                              config=configs, samples=pairs)
                results.append(result)
                args.out.write_text(json.dumps(results, indent=2) + "\n")
                print(width, case, "same output", configs[0]["output"] == configs[1]["output"], flush=True)
    finally:
        for p in procs:
            p.stdin.close()
            p.wait()


def cli(worker_fn):
    if len(sys.argv) > 1 and sys.argv[1] == "worker":
        worker_fn(Path(sys.argv[2]).resolve(), sys.argv[3])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:2")
    parser.add_argument("--tokens", type=int, default=1024)
    parser.add_argument("--cases", required=True)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--calls", type=int, default=3)
    pair(parser.parse_args())


if __name__ == "__main__":
    cli(worker)
