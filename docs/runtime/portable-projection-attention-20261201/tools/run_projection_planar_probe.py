"""One-allocation controls for frozen library-only prototypes."""
import argparse,json,os,subprocess,sys
from pathlib import Path
p=argparse.ArgumentParser()
for key in ('library','native','application','out','tools'):p.add_argument('--'+key,type=Path,required=True)
p.add_argument('--bf16-control',action='store_true')
a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
common=[sys.executable,str(a.library/'benchmarks/benchmark_abgatr_reproducibility.py'),'--native-root',str(a.native),'--application-root',str(a.application),'--tokens','5000','--checkpoint','never','--library-block-graphs','--stochastic-block-graphs','--active-grade-dropout','--experimental-portable','--early-guards','--repeats','15','--warmup','3']
summary=[]
def run(command,mode,log):
 env=dict(os.environ,ABGATR_PORTABILITY_PROBE=mode)
 with log.open('w')as f: return subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT).returncode
for dropout,widths in ((0.1,[32,16]),):
 for width in widths:
  cell=a.out/f'p{dropout}-{width}';cell.mkdir(exist_ok=True)
  command=common+['--out',str(cell),'--widths',str(width),'--dropout',str(dropout)]
  status=run(command,'off',cell/'driver.log')
  if status:raise RuntimeError(('baseline failed',status,str(cell/'driver.log')))
  root=cell/f'cells/5000-{width}/direct/trial-0'
  for mode in ('projection','attention','both'):
   out=a.out/f'p{dropout}-{width}-{mode}'
   command=[sys.executable,str(a.tools/'replay_candidate_reference.py'),'--reference',str(root/'native/result.json'),'--template',str(root/'candidate'),'--library',str(a.library),'--out',str(out),'--portable','--hook','portable_linear_attention_hooks']
   status=run(command,mode,a.out/f'p{dropout}-{width}-{mode}.log')
   row=dict(width=width,dropout=dropout,mode=mode,status=status,out=str(out))
   if (out/'results.json').exists():row['results']=json.loads((out/'results.json').read_text())[0]
   summary.append(row);(a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
   print(json.dumps({k:v for k,v in row.items()if k!='results'}),flush=True)
# Spend extra qualification time only on a prototype with a >2% increment
# over the same-allocation optimized control in at least one initial case.
qualifying=set()
for row in summary:
 if row['status']==0:
  off=json.loads((a.out/f"p{row['dropout']}-{row['width']}"/'results.json').read_text())[0]
  if off['optimized_median_ms']/row['results']['optimized_median_ms']>1.02:qualifying.add(row['mode'])
if qualifying:
 for dropout,widths in ((0.1,[8]),(0.0,[8,16,32])):
  for width in widths:
   cell=a.out/f'p{dropout}-{width}';cell.mkdir(exist_ok=True)
   status=run(common+['--out',str(cell),'--widths',str(width),'--dropout',str(dropout)],'off',cell/'driver.log')
   if status:raise RuntimeError(('baseline failed',status,str(cell)))
   root=cell/f'cells/5000-{width}/direct/trial-0'
   for mode in sorted(qualifying):
    out=a.out/f'p{dropout}-{width}-{mode}'
    command=[sys.executable,str(a.tools/'replay_candidate_reference.py'),'--reference',str(root/'native/result.json'),'--template',str(root/'candidate'),'--library',str(a.library),'--out',str(out),'--portable','--hook','portable_linear_attention_hooks']
    status=run(command,mode,a.out/f'p{dropout}-{width}-{mode}.log')
    row=dict(width=width,dropout=dropout,mode=mode,status=status,out=str(out))
    if (out/'results.json').exists():row['results']=json.loads((out/'results.json').read_text())[0]
    summary.append(row);(a.out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in row.items()if k!='results'}),flush=True)
if a.bf16_control:
 # Two independent pristine Native workers, before attributing any BF16
 # mismatch in FP32 master/Adam states to an optimized implementation.
 template=a.out/'p0.1-16/cells/5000-16/direct/trial-0/native/command.json'
 outputs=[]
 for i in range(2):
  out=a.out/f'pbf16-native-repeat-{i}';out.mkdir(exist_ok=True)
  command=json.loads(template.read_text());command[command.index('--out')+1]=str(out);command[command.index('--tensor-archive-root')+1]=str(out/'arrays');command[command.index('--dtype')+1]='bfloat16'
  status=run(command,'off',out/'run.log')
  if status:raise RuntimeError(('Native BF16 failed',str(out)))
  (out/'command.json').write_text(json.dumps(command,indent=2));outputs.append(json.loads((out/'result.json').read_text()))
 sys.path.insert(0,str(a.library/'benchmarks')); import torch
 from benchmark_library_network import compare
 checks=compare(*[torch.load(o['validation_archive'],weights_only=True,map_location='cpu')for o in outputs])
 (a.out/'bf16-native-control.json').write_text(json.dumps(dict(passed=all(c['passed']for c in checks),checks=len(checks),timing_valid=False,failures=[c for c in checks if not c['passed']]),indent=2)+'\n')
print('DONE',sorted(qualifying),flush=True)
