"""Result-driven CIFAR figure helpers; descriptions are saved alongside vector PDFs."""
import os
from pathlib import Path
import numpy as np
from .cli import config
from .io import read,save


def context():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'serif','font.size':10,'axes.spines.top':False,
        'axes.spines.right':False,'savefig.bbox':'tight','savefig.pad_inches':.08,'pdf.fonttype':42})
    cfg=config(Path(os.environ['FDM_CONFIG']));root=Path(cfg['run_dir']);folder=root/'figures'
    folder.mkdir(exist_ok=True)
    return plt,root,folder,read(root/'report.json')


def resources():
    plt,root,folder,report=context();fields=('online_s','comm_B','endpoint_calls','offline_s','key_B')
    arms=list(report['final_secure_costs']);base=report['final_secure_costs']['official'];x=np.arange(5)
    fig,ax=plt.subplots(figsize=(7.2,3.4));width=.8/len(arms)
    for i,arm in enumerate(arms):
        row=read(root/'secure'/(arm+'.json'));heights=[row['metrics'][f]/base[f] for f in fields]
        low=[min(r['metrics'][f] for r in row['requests'])/base[f] for f in fields]
        high=[max(r['metrics'][f] for r in row['requests'])/base[f] for f in fields]
        ax.bar(x-.4+width*(i+.5),heights,width,label=arm,
               yerr=np.asarray([np.asarray(heights)-low,np.asarray(high)-heights]),capsize=2)
    budgets=read(root/'budget.json')['budgets']
    for j,f in enumerate(fields):ax.plot([j-.42,j+.42],[budgets[f]/base[f]]*2,'k--',linewidth=1)
    ax.set_xticks(x,['Online time','Communication','Endpoint calls','Offline time','Key bytes'])
    ax.set_ylabel('Cost / FSSDM cost');ax.legend(loc='upper center',bbox_to_anchor=(.5,1.3),ncol=3,frameon=False)
    fig.savefig(folder/'five-resources.pdf');plt.close(fig)
    save(folder/'five-resources.caption.json',dict(caption='Five resource costs relative to FSSDM under the configured repetition count. A single request is one observation, not a stability estimate; min/max bars are degenerate for n=1. Dashed marks show frozen budgets. All arms share the backbone, compiler, scratch mechanism, and input schedule.',repetitions={arm:len(read(root/'secure'/(arm+'.json'))['requests']) for arm in arms}))


def pareto():
    plt,root,folder,report=context();fig,axes=plt.subplots(1,2,figsize=(7.2,3.2))
    markers=('o','s','^','D','v')
    for i,arm in enumerate(report['final_quality']):
        q=np.asarray([read(root/f'evaluation/test/{arm}-{seed}/mean.json')['metrics']['fid_std'] for seed in report['training_seeds']])
        for ax,field,factor,label in zip(axes,('comm_B','online_s'),(2**30,1),('Online communication (GiB)','Online time (s)')):
            ax.errorbar(report['final_secure_costs'][arm][field]/factor,q.mean(),yerr=q.std(ddof=1)/np.sqrt(len(q)) if len(q)>1 else None,
                        marker=markers[i%len(markers)],linestyle='none',capsize=3,label=arm)
            ax.set_xlabel(label);ax.set_ylabel('Clean-FID-50k')
    axes[1].legend(frameon=False,loc='upper left',bbox_to_anchor=(1,1));fig.tight_layout()
    fig.savefig(folder/'fid-cost.pdf');plt.close(fig)
    save(folder/'fid-cost.caption.json',dict(caption='Generation quality and measured online costs under fixed topology and the configured seeds. Single-run results have no training-seed error bars and provide descriptive comparisons only. No statistical non-inferiority or stability is asserted by this plot.',training_seeds=report['training_seeds'],sampling_seeds=report['test_sampling_seeds']))


def distribution():
    plt,root,folder,report=context();choice=read(root/'selection.json')
    if not choice['feasible']:
        save(folder/'operator-distribution-unavailable.json',dict(reason='no measured feasible full-search selection'));return
    from .joint_fss_space import CHOICES,Space
    space=Space();fig,axes=plt.subplots(3,1,figsize=(7.2,6.3),layout='constrained')
    from matplotlib.colors import BoundaryNorm
    for ax,codes,options,label,sites in zip(axes,choice['codes'],CHOICES,('SiLU','Attention','GroupNorm'),space.sites):
        image=ax.imshow(codes,aspect='auto',interpolation='nearest',cmap='tab20',
                        norm=BoundaryNorm(np.arange(len(options)+1)-.5,20))
        ax.set_yticks(range(5),[801,601,401,201,1]);ax.set_ylabel(label+'\ntimestep')
        ax.set_xlabel('Network site in frozen profile order')
        fig.colorbar(image,ax=ax,ticks=range(len(options)),pad=.015)
    fig.savefig(folder/'operator-distribution.pdf');plt.close(fig)
    save(folder/'operator-distribution.caption.json',dict(caption='Public operator choices of the frozen full-search architecture by network site and denoising timestep. Colorbar IDs identify candidates separately within each family; the sidecar maps every ID and site to its operator and network path.',
         options=[[list(o) if isinstance(o,tuple) else o for o in group] for group in CHOICES],sites=space.sites))


def q24_table():
    _,root,folder,report=context()
    if report.get('q24_evaluation',{}).get('status')=='cancelled_by_user':
        raise ValueError('bulk Q24 evaluation was cancelled; no Q24 quality table is available')
    lines=[r'\begin{tabular}{lrrrrrr}',r'\hline',
         r'Weight & Float FID & Q24 FID & $\Delta$FID & $\Delta$Acc. & Mean pixel error & Max pixel error \\',r'\hline']
    for key,row in report['q24'].items():
        lines.append(f"{key} & {row['floating']['fid_std']:.3f} & {row['q24']['fid_std']:.3f} & {row['fid_delta']:.3f} & {row['class_acc_delta']:.4f} & {row['numerical']['pixel_mean_abs']:.6f} & {row['numerical']['pixel_max_abs']:.6f} "+r'\\')
    lines += [r'\hline',r'\end{tabular}']
    (folder/'q24-comparison.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save(folder/'q24-comparison.caption.json',dict(caption='Float and independent Q24 simulation on the same 10000 noise IDs, class labels, and seed 8341 for each frozen formal checkpoint. Pixel errors use the [0,1] range. Authenticated execution is compared separately under the configured request count; the 10000-image simulation is not an authenticated benchmark.'))
