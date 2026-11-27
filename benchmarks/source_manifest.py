"""Content-addressed source archive for an uncommitted benchmark checkout."""
import hashlib
import json
import os
import zipfile
from pathlib import Path


def snapshot_sources(root, destination):
    root = Path(root)
    destination = Path(destination)
    destination.mkdir(exist_ok=True, parents=True)
    files = []
    for directory in ("gatr", "benchmarks", "tests"):
        files += [
            p
            for p in (root / directory).rglob("*")
            if p.is_file()
            and p.suffix in (".py", ".cu", ".cuh", ".patch", ".pt")
            and "__pycache__" not in p.parts
        ]
    contents = {str(p.relative_to(root)): p.read_bytes() for p in sorted(files)}
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in contents.items()}
    digest = hashlib.sha256(json.dumps(checksums, sort_keys=True).encode()).hexdigest()
    archive = destination / (digest + ".zip")
    if not archive.exists():
        temporary = destination / (digest + ".tmp-" + str(os.getpid()))
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as output:
            for name, data in contents.items():
                output.writestr(name, data)
            output.writestr("SOURCE_MANIFEST.json", json.dumps(checksums, sort_keys=True, indent=2))
        temporary.replace(archive)
    return dict(sha256=digest, archive=str(archive.resolve()), files=len(contents))
