"""Reuse a pinned Native result; copy its exact paired worker command."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
p=argparse.ArgumentParser();p.add_argument('--reference',type=Path,required=True);p.add_argument('--template',type=Path,required=True);p.add_argument('--library',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--hook');p.add_argument('--reserve-mb',type=int);p.add_argument('--portable',action='store_true');p.add_argument('--trace',action='store_true');a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(a.library/'benchmarks'))
from benchmark_abgatr_reproducibility import environment,summarize
from benchmark_library_network import compare
import torch
command=json.loads((a.template/'command.json').read_text());command[1]=str(a.library/'benchmarks/benchmark_library_network.py');command[command.index('--worker')+1]='candidate';command[command.index('--out')+1]=str(a.out);command[command.index('--tensor-archive-root')+1]=str(a.out/'arrays')
if '--trace' in command:command.remove('--trace')
if a.trace:command.append('--trace')
if a.hook:command += ['--candidate-hook',a.hook]
settings=dict(dtype=command[command.index('--dtype')+1],cache_probabilities='--no-cache-probabilities' not in command,memory_budget_gb=48,cache_graph_fraction=1/12,experimental_ampere=False,experimental_hopper=False,experimental_portable=a.portable,dropout=float(command[command.index('--dropout')+1]),autotune_matmul='--autotune-matmul' in command)
env=environment(SimpleNamespace(**settings));env['PYTHONPATH']=str(Path(__file__).resolve().parent)+os.pathsep+env.get('PYTHONPATH','')
native=json.loads(a.reference.read_text());env['GATR_COMPENSATED_CACHE_RESERVE_MB']=str(a.reserve_mb if a.reserve_mb is not None else max(8192,__import__('math').ceil(native['peak_bytes']*1.1/2**20)))
(a.out/'command.json').write_text(json.dumps(command,indent=2));(a.out/'runtime-settings.json').write_text(json.dumps({k:v for k,v in env.items() if k.startswith('GATR_') or k=='CUBLAS_WORKSPACE_CONFIG'},indent=2))
with (a.out/'run.log').open('w') as log:status=subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT)
if status.returncode:raise SystemExit(status.returncode)
candidate=json.loads((a.out/'result.json').read_text());assert all(native[k]==candidate[k] for k in ('tokens','width','scalars','dtype','dropout','seed','rng_protocol','checkpoint_blocks','data_variants','application_runtime_optimizations','application_cuda_graphs'));assert len(native['samples'])==len(candidate['samples'])
checks=compare(torch.load(native['validation_archive'],weights_only=True,map_location='cpu'),torch.load(candidate['validation_archive'],weights_only=True,map_location='cpu'));(a.out/'precision.json').write_text(json.dumps(checks,indent=2));bad=[c for c in checks if not c['passed']]
if bad:print(json.dumps(dict(passed=False,failures=bad[:3],failed_tensors=len(bad))),flush=True);raise SystemExit(1)
row=summarize([(native,candidate)],native['tokens'],native['width'],SimpleNamespace(**settings));row['checks']=len(checks);row['reserve_mb']=int(env['GATR_COMPENSATED_CACHE_RESERVE_MB']);(a.out/'results.json').write_text(json.dumps([row],indent=2));print(json.dumps(row),flush=True)
