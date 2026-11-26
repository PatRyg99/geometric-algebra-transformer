"""Compare deterministic AB-GATr tensors and parameter gradients across two package revisions."""
import argparse
import os
from pathlib import Path
import json
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch

from paired import ROOT, WIDTHS, make_case, tensors


def snapshot(checkout, device, directory):
    sys.path[:0] = [str(checkout.resolve()), str(ROOT), str(ROOT / "src")]
    import gatr
    assert Path(gatr.__file__).resolve().parent.parent == checkout.resolve()
    torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    for width in WIDTHS:
        run, model = make_case("abgatr", width, 1024, device)
        model.train()
        outputs = [t for t in tensors(run()) if t.is_floating_point() and t.numel()]
        sum(t.square().mean() for t in outputs).backward()
        grads = {name:p.grad.detach().cpu() for name,p in model.named_parameters() if p.grad is not None}
        torch.save({"outputs":{i:t.detach().cpu() for i,t in enumerate(outputs)},"gradients":grads},
                   directory/f"{width}.pt")
        del grads, outputs, run, model


def compare(a, b):
    assert a.keys() == b.keys()
    count = total = 0
    max_abs = 0.
    for key, x in a.items():
        y = b[key]
        assert x.shape == y.shape and x.dtype == y.dtype == torch.float32
        assert torch.isfinite(x).all() and torch.isfinite(y).all()
        total += x.numel()
        count += (x.contiguous().view(torch.int32) != y.contiguous().view(torch.int32)).sum().item()
        max_abs = max(max_abs, (x-y).abs().max().item())
    return dict(unequal_elements=count, elements=total, max_absolute=max_abs)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "snapshot":
        snapshot(Path(sys.argv[2]), torch.device(sys.argv[3]), Path(sys.argv[4]))
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--stock", required=True, type=Path)
        parser.add_argument("--branch", required=True, type=Path)
        parser.add_argument("--device", required=True)
        parser.add_argument("--out", required=True, type=Path)
        args = parser.parse_args()
        with TemporaryDirectory() as tmp:
            dirs = [Path(tmp)/n for n in ("stock","branch")]
            for path, checkout in zip(dirs,(args.stock,args.branch)):
                path.mkdir()
                subprocess.run([sys.executable,__file__,"snapshot",str(checkout),args.device,str(path)],
                               env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=":4096:8"),check=True)
            rows = []
            for width in WIDTHS:
                a,b = [torch.load(d/f"{width}.pt",map_location="cpu",weights_only=True) for d in dirs]
                rows.append(dict(width=width,scalars=4*width,
                                 outputs=compare(a["outputs"],b["outputs"]),
                                 gradients=compare(a["gradients"],b["gradients"])))
            args.out.write_text(json.dumps(rows,indent=2)+"\n")
