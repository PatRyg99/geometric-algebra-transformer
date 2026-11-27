#!/usr/bin/env python3
"""Run a JSON list of benchmark argv lists sequentially, retaining all logs.

CUDA_VISIBLE_DEVICES is inherited. --wait-pid can queue behind an earlier local
job on the same GPU. Failures do not abort remaining independent diagnostics.
"""
import argparse
import json
import os
import subprocess
import time
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("configuration", type=Path)
p.add_argument("--wait-pid", type=int)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
a.out.mkdir(parents=True, exist_ok=True)
if a.wait_pid:
    while True:
        try:
            os.kill(a.wait_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(2)
results = []
for index, job in enumerate(json.loads(a.configuration.read_text())):
    required = job.get("requires", [])
    completed = {row["name"]: row.get("returncode") for row in results}
    if any(completed.get(name) != 0 for name in required):
        row = dict(
            name=job["name"],
            status="skipped",
            reason="Required validation did not pass",
            requires=required,
        )
        results.append(row)
        (a.out / "index.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(row), flush=True)
        continue
    start = time.time()
    log = a.out / (job["name"] + ".log")
    environment = os.environ.copy()
    environment.update(job.get("environment", {}))
    with log.open("w") as stream:
        result = subprocess.run(
            job["argv"], env=environment, stdout=stream, stderr=subprocess.STDOUT
        )
    row = dict(
        name=job["name"],
        argv=job["argv"],
        environment=job.get("environment", {}),
        started_utc=start,
        elapsed_s=time.time() - start,
        returncode=result.returncode,
        log=str(log),
    )
    results.append(row)
    (a.out / "index.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(row), flush=True)
