"""Rebuild tolerance-study tables, CSVs, and static scientific figures from raw pairs."""
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parent
RAW=HERE/'results'
FIG=HERE/'figures'
PROFILE='norm_release+views+graph_release'
PHASES=('inference','forward','backward','train')
MIB=2**20


def read(name):
    path=RAW/(name+'.json')
    return json.loads(path.read_text()) if path.exists() else []


def write_csv(name,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (HERE/name).open('w',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=keys,lineterminator="\n");writer.writeheader();writer.writerows(rows)


def table(headers,rows):
    line=lambda row:'| '+' | '.join(map(str,row))+' |'
    return '\n'.join([line(headers),line(['---']*len(headers)),*(line(r) for r in rows)])


def stats(r):
    pairs=r['samples']
    times=np.array([[a['ms'],b['ms']] for a,b in pairs])
    ratio=times[:,0]/times[:,1]
    rng=np.random.default_rng(1892)
    low,high=np.quantile(np.median(rng.choice(ratio,(10000,len(ratio)),replace=True),axis=1),(.025,.975))
    value=dict(width=r['width'],scalars=r['scalars'],variant=r['variant'],case=r['case'],
               tokens=r.get('tokens',1024),pairs=len(pairs),
               reference_ms=np.median(times[:,0]),candidate_ms=np.median(times[:,1]),
               speedup=np.median(ratio),ci_low=low,ci_high=high,
               passed=r.get('precision',{}).get('passed',''))
    for key in ('peak_bytes','tape_bytes','retained_graph_bytes','resident_bytes','allocated_peak_bytes','reserved_bytes'):
        for i,label in enumerate(('reference','candidate')):
            values=[pair[i][key] for pair in pairs if key in pair[i]]
            if values:value[label+'_'+key]=statistics.median(values)
    value['resident_validation_added_bytes']=r.get('resident_added_bytes','')
    value['validation_and_warmup_ms']=r.get('validation_and_warmup_ms','')
    for name,sub in r.get('precision',{}).items():
        if isinstance(sub,dict):
            for key in ('max_absolute','mismatched','presence_mismatches','global_relative_l2'):
                value[name+'_'+key]=sub.get(key,'')
    return value


def label(r):
    return [f"{r['width']}/{r['scalars']}",r['case'],f"{r['reference_ms']:.2f}",f"{r['candidate_ms']:.2f}",
            f"{r['speedup']:.3f} [{r['ci_low']:.3f}, {r['ci_high']:.3f}]",str(r.get('passed',''))]


def main():
    FIG.mkdir(exist_ok=True)
    allrows=[];errors=[]
    for path in sorted(RAW.glob('tolerance-*.json')):
        if any(s in path.stem for s in ('profile','micro','training','adjoint')):continue
        records=read(path.stem)
        if not isinstance(records,list):continue
        for r in records:
            if 'samples' in r:
                allrows.append(dict(series=path.stem,**stats(r)))
            elif 'error' in r:errors.append(dict(series=path.stem,**r))
    write_csv('tolerance-timings.csv',allrows)
    write_csv('tolerance-errors.csv',errors)
    lookup=lambda series:[r for r in allrows if r['series']==series]
    native=lookup('tolerance-accepted-native')
    prior=lookup('tolerance-accepted-prior')
    header=['MV/scalars','Phase','Reference ms','Candidate ms','Paired speedup × [95% CI]','Tolerance passed']
    tables=['# Tolerance study measurements',
            'Final native comparison uses 31 alternating pairs; the prior comparison uses 21. 10,000 paired-median bootstrap resamples. ',
            '## Complete AB-GATr, native Qualcomm reference',table(header,[label(r) for r in native]),
            '## Complete AB-GATr, prior implementation reference',table(['Variant',*header],[[('A/A' if r['variant']=='aa' else 'Recommended'),*label(r)] for r in prior]),
            '## Experimental combined kernels and graph replay',
            'These profiles pass the full-model mean-loss gate but fail some composed random-adjoint cases. They are excluded from the recommended profile.',
            table(header,[label(r) for r in lookup('tolerance-final-native')])]
    for name in ('tolerance-norm-screen','tolerance-production-kernels','tolerance-manual-graphs'):
        rows=[r for r in lookup(name) if r['case']=='train']
        tables += ['## '+name,table(['Variant',*header],[[r['variant'],*label(r)] for r in rows])]
    screen=[r for r in allrows if 'screen' in r['series'] and r['case']=='train']
    tables += ['## All screened combined forward/backward experiments',
               table(['Series','Variant',*header],[[r['series'],r['variant'],*label(r)] for r in screen])]
    tables += ['## Failed experiments',table(['Series','Width','Variant','Error'],
               [[r['series'],r['width'],r['variant'],r['error'].replace('|','/')[:220]] for r in errors])]
    memory=[]
    for r in native:
        memory.append([f"{r['width']}/{r['scalars']}",r['case'],
                       f"{r['reference_peak_bytes']/MIB:.2f}",f"{r['candidate_peak_bytes']/MIB:.2f}",
                       f"{r.get('reference_retained_graph_bytes',0)/MIB:.2f}",
                       f"{r.get('candidate_retained_graph_bytes',0)/MIB:.2f}",
                       f"{r.get('candidate_resident_bytes',0)/MIB:.2f}",
                       f"{r.get('candidate_reserved_bytes',0)/MIB:.2f}"])
    tables += ['## Complete-model memory',
               'Graph caches are resident allocations, excluded from the incremental transient peaks. The reference timing shares the process and graph pools. Do not subtract the transient peaks to claim total-memory savings.',
               table(['MV/scalars','Phase','Reference transient peak MiB','Candidate transient peak MiB',
                      'Reference tape MiB','Candidate tape MiB','Candidate resident above warm fixture MiB',
                      'Candidate process reserved MiB'],memory)]
    upt=lookup('tolerance-accepted-upt')
    tables += ['## AB-UPT reference',
               'Reference ms is optimized AB-GATr; candidate ms is AB-UPT. A ratio above 1 means AB-UPT is faster. These architectures have different functions and parameter counts.',
               table(['UPT configuration',*header],[[r['variant'],*label(r)] for r in upt])]
    micro=[]
    for r in read('tolerance-micro'):
        for phase in ('inference','forward','backward'):
            z=stats(dict(r,case=phase,samples=r[phase],precision=dict(passed=r['accepted'])))
            micro.append(dict(component=r['case'],**z))
    write_csv('tolerance-micro.csv',micro)
    tables += ['## Isolated component timings',table(['Component',*header],[[r['component'],*label(r)] for r in micro])]
    tables += ['## Isolated component memory',
               'Incremental peak allocations exclude inputs and parameters. Backward tape is constructed before the backward timer and peak reset.',
               table(['Component','MV/scalars','Phase','Reference peak MiB','Candidate peak MiB','Reference tape MiB','Candidate tape MiB'],
                     [[r['component'],f"{r['width']}/{r['scalars']}",r['case'],
                       f"{r.get('reference_peak_bytes',0)/MIB:.3f}",f"{r.get('candidate_peak_bytes',0)/MIB:.3f}",
                       f"{r.get('reference_tape_bytes',0)/MIB:.3f}",f"{r.get('candidate_tape_bytes',0)/MIB:.3f}"] for r in micro])]
    tables += ['## Isolated forward arithmetic',
               'Dispatcher counts cover recognized PyTorch operations. Zero means the profiler lacks visibility into custom Triton or captured work. Sparse GP logical FLOPs count 192 multiplications plus 176 additions per multivector, excluding checks and indexing.',
               table(['Component','MV/scalars','Reference dispatcher FLOPs','Candidate dispatcher FLOPs','Candidate arithmetic interpretation'],
                     [[r['case'],f"{r['width']}/{r['scalars']}",*r['dispatcher_forward_flops'],
                       str(368*r['tokens']*r['width'])+' sparse logical FLOPs' if r['case']=='gp' else
                       'Same logical operation; replay/fusion reduces overhead'] for r in read('tolerance-micro')])]
    profiles=read('tolerance-profile')+read('tolerance-profile-accepted')
    write_csv('tolerance-flops.csv',[{k:v for k,v in r.items() if k!='top_operators'} for r in profiles])
    tables += ['## Dispatcher FLOPs and CUDA event counts',
               'Dispatcher FLOPs omit Triton and attention kernels. Graph replay hides captured ATen operators. Zero or reduced dispatcher counts for a graph are not arithmetic savings. The flash and graph profiles execute the same forward arithmetic for normal single-call use.',
               table(['MV/scalars','Variant','Phase','Dispatcher FLOPs','CUDA events','Copy calls'],
                     [[f"{r['width']}/{r['scalars']}",r['variant'],r['case'],r['counted_dispatcher_flops'],r['cuda_events'],r['copy_calls']] for r in profiles])]
    (HERE/'tolerance-tables.md').write_text('\n\n'.join(tables)+'\n')
    # Main comparison with per-width bootstrap intervals.
    if native:
        fig,axes=plt.subplots(1,2,figsize=(12,4),sharey=True)
        for ax,rows,title in zip(axes,(native,[r for r in prior if r['variant']==PROFILE]),
                                 ('Against native Qualcomm','Against prior implementation')):
            for width in (8,16,32):
                rr=[r for r in rows if r['width']==width]
                xs=[PHASES.index(r['case']) for r in rr]
                yy=np.array([r['speedup'] for r in rr]);lo=np.array([r['ci_low'] for r in rr]);hi=np.array([r['ci_high'] for r in rr])
                if rr:ax.errorbar(xs,yy,yerr=[yy-lo,hi-yy],marker='o',capsize=4,label=f'{width}/{4*width}')
            ax.axhline(1,color='gray',linestyle='--');ax.set_xticks(range(4),['Inference','Forward','Backward','Combined'])
            ax.set_title(title);ax.grid(alpha=.2);ax.legend(title='MV/scalars')
        axes[0].set_ylabel('Paired runtime speedup × (95% CI)');fig.tight_layout()
        fig.savefig(FIG/'tolerance-speedups.png',dpi=180);plt.close(fig)
    # Cumulative stages, all against prior implementation. Different screens remain identifiable.
    stage_sources=[('Norm only','tolerance-norm-screen','norm_fused'),
                   ('Graph only','tolerance-manual-graphs','views+manual_graphs'),
                   ('Norm + graph','tolerance-accepted-prior',PROFILE)]
    fig,ax=plt.subplots(figsize=(9,4))
    for width in (8,16,32):
        xx=[];yy=[];lo=[];hi=[]
        for i,(_,series,variant) in enumerate(stage_sources):
            match=[r for r in lookup(series) if r['width']==width and r['case']=='train' and r['variant']==variant]
            if not match:continue
            r=match[0];xx.append(i);yy.append(r['speedup']);lo.append(r['speedup']-r['ci_low']);hi.append(r['ci_high']-r['speedup'])
        ax.errorbar(xx,yy,yerr=[lo,hi],capsize=4,marker='o',label=f'{width}/{4*width}')
    ax.set_xticks(range(len(stage_sources)),[r[0] for r in stage_sources]);ax.axhline(1,color='gray',linestyle='--')
    ax.set_ylabel('Combined training speedup vs prior ×');ax.legend(title='MV/scalars');ax.grid(alpha=.2);fig.tight_layout()
    fig.savefig(FIG/'tolerance-stages.png',dpi=180);plt.close(fig)
    if native:
        rr=[r for r in native if r['case']=='train']
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        xs=np.arange(len(rr))
        axes[0].bar(xs-.18,[r['reference_peak_bytes']/MIB for r in rr],.36,label='Reference')
        axes[0].bar(xs+.18,[r['candidate_peak_bytes']/MIB for r in rr],.36,label='Candidate')
        axes[0].set_title('Combined training transient peaks');axes[0].set_ylabel('MiB');axes[0].legend()
        axes[1].bar(xs,[r.get('candidate_resident_bytes',0)/MIB for r in rr],.55,color='tab:orange')
        axes[1].set_title('Candidate resident above warm fixture');axes[1].set_ylabel('MiB')
        for ax in axes:
            ax.set_xticks(xs,[f"{r['width']}/{r['scalars']}" for r in rr]);ax.set_xlabel('MV/scalars');ax.grid(axis='y',alpha=.2)
        fig.tight_layout();fig.savefig(FIG/'tolerance-memory.png',dpi=180);plt.close(fig)
    if micro:
        fig,axes=plt.subplots(1,2,figsize=(11,4))
        components=('gp','norm','linear','mlp')
        for ax,phase in zip(axes,('inference','backward')):
            for width in (8,16,32):
                xx=[];yy=[]
                for i,component in enumerate(components):
                    matches=[r for r in micro if r['width']==width and r['component']==component and r['case']==phase]
                    if matches:xx.append(i);yy.append(matches[0]['speedup'])
                ax.plot(xx,yy,marker='o',label=f'{width}/{4*width}')
            ax.set_xticks(range(4),['GP*','Norm','Scalar linear*','MLP graph'])
            ax.set_title(phase);ax.axhline(1,color='gray',linestyle='--');ax.grid(alpha=.2);ax.legend()
        axes[0].set_ylabel('Isolated speedup vs reference ×');fig.suptitle('* Experimental options; complete profile gate also required')
        fig.tight_layout();fig.savefig(FIG/'tolerance-components.png',dpi=180);plt.close(fig)
    print('Wrote',len(allrows),'timing rows,',len(profiles),'profiles,',len(errors),'error records',flush=True)

if __name__=='__main__':main()
