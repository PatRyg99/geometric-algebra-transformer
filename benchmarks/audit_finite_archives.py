"""Audit every retained tensor in isolated-library validation archives on CPU."""
import argparse
import json
import time
from pathlib import Path

import torch


def tensors(value, path=""):
    if isinstance(value, torch.Tensor):
        yield path, value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield from tensors(child, path + "/" + str(key))
    elif isinstance(value, (list, tuple)):
        for key, child in enumerate(value):
            yield from tensors(child, path + "/" + str(key))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = []
    start = time.time()
    for metadata in sorted(args.root.glob("*/*/result.json")):
        info = json.loads(metadata.read_text())
        path = Path(info["validation_archive"])
        values = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        count = elements = byte_count = 0
        failed = []
        for name, tensor in tensors(values):
            count += 1
            elements += tensor.numel()
            byte_count += tensor.numel() * tensor.element_size()
            if tensor.is_floating_point() or tensor.is_complex():
                bad = int((~torch.isfinite(tensor)).sum())
                if bad:
                    failed.append(dict(path=name, nonfinite=bad))
        rows.append(
            dict(
                tokens=info["tokens"],
                width=info["width"],
                side=info["side"],
                metadata=str(metadata),
                archive=str(path),
                tensors=count,
                elements=elements,
                tensor_bytes=byte_count,
                nonfinite=failed,
                passed=not failed,
            )
        )
        del values
    result = dict(
        archives=len(rows),
        tensors=sum(r["tensors"] for r in rows),
        elements=sum(r["elements"] for r in rows),
        passed=bool(rows) and all(r["passed"] for r in rows),
        elapsed_s=time.time() - start,
        rows=rows,
        note="Finiteness of retained initial/final outputs, gradients, parameters and optimizer states. This does not turn an OOM/unpaired case into a valid accuracy or speed comparison.",
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "rows"}))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
