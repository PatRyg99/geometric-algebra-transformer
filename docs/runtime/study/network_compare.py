"""Paired AB-GATr/AB-UPT timings on the same surface, volume and anchor workload."""
import contextlib
import gc
import json
import os
from pathlib import Path
import sys
import time

import torch

from paired import ROOT, cli, digest, tensors

VARIANTS = ("config", "parameters", "features")


def fixture(tokens, device):
    """Positive positions in groups of four, with the same radius and provided pooling edges."""
    generator = torch.Generator(device=device).manual_seed(6017)

    def branch(size, scalars):
        idx = torch.arange(size, device=device)
        group = idx[::4]
        tile = idx // 4
        center = torch.stack((tile % 16, tile // 16 % 16, tile // 256), dim=-1).float()
        pos = (1 + .02 * center +
               .001 * torch.rand(size, 3, device=device, generator=generator))
        return dict(pos=pos, x_vecs=torch.rand(size, 1, 3, device=device, generator=generator),
                    x=torch.rand(size, scalars, device=device, generator=generator),
                    batch=torch.zeros_like(idx), anchors_index=group, query_index=idx[idx % 4 != 0],
                    scale0_sampling_index=group, scale0_pool_source=idx, scale0_pool_target=tile)

    return dict(geometry=branch(tokens//2, 2), domain=branch(tokens, 3), flow={})


def make_model(architecture, variant, width, tokens, device):
    from src.vascul_aid.models.architectures.abgatr import ABGATr
    from src.vascul_aid.models.architectures.abupt import ABUPTWrapper

    # A transitive architecture import sets global matmul precision to high.
    # Restore the benchmark's FP32 contract after both imports have completed.
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.manual_seed(6017 + width)
    data = fixture(tokens, device)
    if architecture == "gatr":
        model = ABGATr(2, 2, 2, 3, d_model=width, num_attn_heads=4, blocks="scscscscs",
                       num_boundary_blocks=2, num_domain_blocks=2, dropout_probability=0.,
                       pooling_mode="message_passing")
        dim, heads = 20 * width, 4
    else:
        dim, heads = {"config":(192,3), "parameters":(max(54,6*width),3), "features":(20*width,4)}[variant]
        model = ABUPTWrapper(use_pos=True, volume_input_dim=9, surface_input_dim=8,
                             dim=dim, num_heads=heads, blocks="pscscscscs", geometry_depth=1,
                             num_volume_blocks=2, num_surface_blocks=2, radius=9,
                             dropout_prob=0., pooling_mode="message_passing")

    model = model.to(device)
    if architecture == "upt":
        geometry = data["geometry"]
        src, dst = model.encoder.compute_src_and_dst_indices(geometry["pos"] * 1000,
                                                             geometry["anchors_index"])
        assert src.numel() == geometry["pos"].shape[0]
        assert torch.equal(dst, geometry["anchors_index"][src // 4])

    return model, data, dict(real_features=dim, heads=heads,
                             params=sum(p.numel() for p in model.parameters()))


def task_outputs(result):
    return tuple(t for t in tensors(result) if t.is_floating_point() and t.numel() and t.ndim >= 2)


def prepare(model, data, phase):
    if phase == "backward":
        values = task_outputs(model(data))
        loss = sum(t.square().mean() for t in values)
        return loss.backward
    if phase == "inference":
        @torch.no_grad()
        def infer():
            return model(data)
        return infer
    if phase == "forward":
        return lambda: model(data)
    def train():
        result = model(data)
        sum(t.square().mean() for t in task_outputs(result)).backward()
        return result
    return train


def setup_device(checkout, device):
    sys.path[:0] = [str(checkout), str(ROOT), str(ROOT/"src")]
    import gatr

    assert Path(gatr.__file__).resolve().parents[1] == checkout
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def worker(checkout, device_name):
    device = torch.device(device_name)
    setup_device(checkout, device)
    side = "gatr" if os.environ["GATR_STUDY_SIDE"] == "0" else "upt"
    stream = sys.stdout
    model = data = None

    with contextlib.redirect_stdout(sys.stderr):
        for line in sys.stdin:
            request = json.loads(line)
            if request["cmd"] == "setup":
                model = data = None
                gc.collect()
                torch.cuda.empty_cache()
                phase, variant = request["case"].split("-")
                model, data, config = make_model(side, variant, request["width"], request["tokens"], device)
                config["tf32_matmul"] = torch.backends.cuda.matmul.allow_tf32
                config["matmul_precision"] = torch.get_float32_matmul_precision()
                model.train(phase != "inference")
                initial = model(data)
                output = task_outputs(initial)
                shapes = sorted(tuple(t.shape) for t in output)
                points = request["tokens"]
                expected = sorted((n,1,d) for n in (points//8,3*points//8,points//4,3*points//4) for d in (1,3))
                assert shapes == expected, (side, shapes, expected)
                assert all(t.isfinite().all() for t in output)
                evidence = digest(output)
                del initial, output
                for _ in range(2):
                    warm = prepare(model, data, phase)
                    value = warm()
                    model.zero_grad(set_to_none=True)
                    del value, warm
                torch.cuda.synchronize()
                reply = dict(architecture=side, output=evidence, output_shapes=shapes, **config)
            else:
                samples = []
                for _ in range(request["calls"]):
                    base = torch.cuda.memory_allocated()
                    run = prepare(model, data, phase)
                    torch.cuda.synchronize()
                    live = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter_ns()
                    value = run()
                    if phase == "train":
                        model.zero_grad(set_to_none=True)
                    torch.cuda.synchronize()
                    samples.append(dict(ms=(time.perf_counter_ns()-start)/1e6,
                                        peak_bytes=torch.cuda.max_memory_allocated()-live,
                                        retained_graph_bytes=live-base))
                    del value, run
                    model.zero_grad(set_to_none=True)
                reply = dict(ms=sum(s["ms"] for s in samples)/len(samples),
                             peak_bytes=max(s["peak_bytes"] for s in samples),
                             retained_graph_bytes=max(s["retained_graph_bytes"] for s in samples))
            print(json.dumps(reply),file=stream,flush=True)


if __name__ == "__main__":
    cli(worker)
