"""Replot article figures, using forward fields, measured series and short PINN logs.
Digitized coordinates enter only after solving. No training is performed here.
"""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
from paper_solver import BASE, GRID, SEEDS, ROOT, sample_key, jobs
from research.morphology import euler, s2, first_minimum

BLACK, RED, BLUE, GREEN = '#17232e', '#c33230', '#1869ac', '#087e76'
COLORS = [BLUE,'#6f499a','#ae6617',GREEN,BLACK]
SYMBOL = [r'$\phi_0$', '$M$', r'$\kappa$', '$m_p$', r'$\chi_{\rm FH}$']
TIMES = (0,120,520,5000)
END = .02
plt.rcParams.update({'font.size':10.5,'text.color':BLACK,'axes.labelcolor':BLACK,
                     'axes.edgecolor':BLACK,'axes.titlesize':11.5,'axes.linewidth':.85,
                     'xtick.direction':'in','ytick.direction':'in','figure.titlesize':14,
                     'legend.frameon':False,'legend.fontsize':9})


def load_data(folder=None):
    with np.load(ROOT/'docs/paper_data.npz',allow_pickle=False) as z:
        d = dict(z)
    if folder:
        found = 0
        for job in jobs():
            path = folder/(sample_key(*job)+'.npz')
            if path.is_file():
                with np.load(path,allow_pickle=False) as z:
                    required = {k for k in d if k==path.stem or k.startswith(path.stem+'_')}
                    if set(z.files)!=required:
                        raise ValueError(f'Incomplete rerun {path}')
                    d.update(dict(z))
                    found += 1
        if not found:
            raise ValueError('No matching forward files')
        print(f'Using {found} reruns. Other trajectories from archive.')
    with np.load(ROOT/'research/reference/digitized_fields.npz',allow_pickle=False) as z:
        d.update(dict(z))
    return d


def trajectory(d, key, method='E', mobility=1.):
    """E: four-connected Euler. P: a separate diagnostic on the same fields."""
    a = d[key]
    tau, le, lp = d[key+'_meta']
    if not np.all(np.diff(a[:,0])>0) or method not in ('E','P'):
        raise ValueError(key)
    # Exclude the initial noise transient, as in the V3 experiment.
    j, length = (1,le) if method=='E' else (3,lp)
    i = np.argmax(np.where(a[:,0]>=tau,a[:,j],-np.inf))
    t, count = a[i:,0]/mobility, a[i:,j]
    assert t[-1]>=END-1e-12 and i>0 and count[0]>0
    stop = next(iter(np.flatnonzero(count<=0)),len(count))
    y = np.full_like(t,np.nan)
    y[:stop] = length*np.sqrt(count[0]/count[:stop])
    ft = np.geomspace(t[0],END,201)
    def fit(values):
        v = np.interp(ft,t,values)
        return np.polyfit(np.log(ft),np.log(v),1)[0] if np.all(v>0) else np.nan
    vals = dict(t_tr=t[0],lambda_D=length,alpha=fit(y),alpha_F=fit(a[i:,5]),
                ring=fit(a[i:,6]),delta015=np.interp(t[0]+.015,t,y)-length)
    return vals,t,y


def sweep(d):
    """Require all five seeds. A non-positive Euler invalidates the affected length."""
    summaries, curves = {}, {}
    for axis, values in GRID.items():
        for val in values:
            same = axis=='M' or val==getattr(BASE,axis)
            name = 'base' if same else axis+'_'+str(val)
            for mode in ('E','P'):
                key = axis,val,mode
                results = [trajectory(d,sample_key(name,seed),mode,val if axis=='M' else 1.)
                           for seed in SEEDS]
                z = {}
                for k in results[0][0]:
                    v = np.array([r[0][k] for r in results])
                    z[k] = (v.mean(),v.std(ddof=1),np.isfinite(v).sum())
                summaries[key] = z
                lag = np.linspace(0,END-max(r[1][0] for r in results),251)
                increments = np.array([np.interp(lag,t-t[0],y)-p['lambda_D'] for p,t,y in results])
                curves[key] = (lag,increments.mean(0),increments.std(0,ddof=1))
    return summaries,curves


def comparisons(d, results, dest):
    with (ROOT/'research/reference/57.csv').open(encoding='utf-8-sig') as f:
        targets = {(r['axis'],float(r['value'])):{k:float(r[k]) for k in
                   ('t_tr','lambda_D','alpha','alpha_F')} for r in csv.DictReader(f)}
    for axis in GRID:
        for val, ref in d['ref6_'+axis]:
            targets[axis,val]['delta015'] = ref
    rows = []
    for (axis,val), target in targets.items():
        for k,paper in target.items():
            include = axis=='phi0' or val!=getattr(BASE,axis)
            row = dict(axis=axis,value=val,metric=k,reference=paper,include=int(include))
            for mode in ('E','P'):
                m,s,n = results[axis,val,mode][k]
                row.update({mode:m,mode+'_sd':s,mode+'_n':n})
                if k=='alpha_F':
                    row[mode+'_ring'] = results[axis,val,mode]['ring'][0]
            rows.append(row)
    with (dest/'paper_scores.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,lineterminator='\n',fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    for k in ('t_tr','lambda_D','alpha','alpha_F','delta015'):
        pts = [r for r in rows if r['include'] and r['metric']==k]
        for mode in (['E','P','E_ring','P_ring'] if k=='alpha_F' else ['E','P']):
            err = np.array([100*abs(r[mode]/r['reference']-1) for r in pts])
            common = np.array([np.isfinite(r['E']) and np.isfinite(r['P']) for r in pts])
            print(k,mode,'valid',np.isfinite(err).sum(),'MAPE %.5f / common %.5f'%
                  (np.nanmean(err),np.mean(err[common])))
    return targets


def save(fig, dest, name):
    fig.savefig(dest/(name+'.png'),dpi=165,bbox_inches='tight',pad_inches=.14,facecolor='white')
    plt.close(fig)


def fields(d, dest, number, test=False):
    """Compare decoded paper panels to independent seed-42 fields on one color scale."""
    two = number==2
    cols, times = (4,TIMES) if two else (3,(800,12000))
    fig, grid = plt.subplots(2 if two else 4,cols,figsize=(11,6.1) if two else (9,11),
                             layout='constrained')
    fig.suptitle(f'Fig. {number}    /    '+('Time step refinement' if test else 'Morphology over time' if two else 'Effect of initial volume fraction'))
    for i,row in enumerate(grid):
        for j,ax in enumerate(row):
            phi = .4 if two else (.26,.45,.5)[j]
            t = times[j] if two else times[i//2]
            sim = sample_key('base' if two else 'phi0_'+str(phi),42)+'_u'+str(t)
            key = f'f{number}_{phi}_{t}' if i%2==0 else sim
            if test:
                key = sim.replace('run_','fine_') if i%2 else sim
            ax.set(xticks=[],yticks=[])
            im = ax.imshow(d[key],cmap='YlGnBu',interpolation='nearest',vmin=0,vmax=1)
            if not j:
                labels = ('Baseline','Refined time steps') if test else ('Paper  /  decoded','Simulation  /  seed 42')
                ax.set_ylabel(labels[i%2]
                              + ('' if two else f'\nt = {t/1e6:g}'),fontsize=10)
            if not i:
                ax.set_title(f't = {t/1e6:g}' if two else rf'$\phi_0={phi:.2f}$')
    fig.colorbar(im,ax=grid,shrink=.65,aspect=36,orientation='horizontal',pad=.015,
                 label=r'Polymer volume fraction  $\phi$')
    save(fig,dest,f'Fig{number:02}'+('_test' if test else ''))


def fig3(d,dest,mode='E',overlay=False):
    """Keep the three panels in article order, including the log-log inset."""
    alt = mode=='P'
    key = sample_key('base',42)
    a = d[key]
    count = a[:,3]/(4*np.pi) if alt else a[:,1]
    info,t,y = trajectory(d,key,mode)
    tr = info['t_tr']
    if not overlay:
        print('Fig3',mode,'peak',count[a[:,0]==tr],info)
    fig,axes = plt.subplots(3,1,figsize=(7.4,10.9),layout='constrained')
    fig.suptitle('Fig. 3    /    '+('Interface proxy test' if alt else 'Euler reconstruction'))
    ax = axes[0]
    sel = (a[:,0]>=3e-5)&(a[:,0]<=END)
    for early in (True,False):
        w = sel & ((a[:,0]<=tr) if early else (a[:,0]>=tr))
        ax.semilogx(a[w,0],count[w],'--' if early else '-',lw=1.7,color=RED if early else BLACK,
                    label='Before peak' if early else 'After peak')
    if overlay:
        ax.plot(*d['ref3a'].T,'o',mfc='none',mec=BLUE,ms=4,label='Paper readings')
    ax.set(xlim=(3e-5,.023),ylim=(-20,1550),xlabel='t',
           ylabel=r'$P/(4\pi)$' if alt else r'$\chi_E$')
    ax.set_title('(a)    '+('Crossing count, rescaled' if alt else 'Euler characteristic'),loc='left')
    ax.legend(loc='upper right')
    ax = axes[1]
    for i,stamp in enumerate(TIMES):
        threshold = .4 if alt and i==0 else .41
        r,_,z = s2(d[key+'_u'+str(stamp)]>=threshold)
        ax.plot(r,z,color=[BLUE,RED,BLACK,BLACK][i],ls=[':','-.','-','--'][i],
                label=f't = {stamp/1e6:g}',lw=1.5)
    if overlay:
        # These are digitized coordinates, not extrema estimated from the simulated curves.
        points = d['ref3b'][1:,1:3]
        ax.plot(*points.T,ls='none',marker='o',ms=6,mec=BLUE,mew=1.3,mfc='white',
                label='First minima in paper',zorder=5)
    ax.set(xlim=(0,.25),ylim=(-.02,1.04),xlabel='r',ylabel=r'$S_2(r)/S_2(0)$')
    ax.set_title(r'(b)    Normalized correlation    /    initial cutoff '+('0.40' if alt else '0.41'),loc='left')
    ax.legend(loc='upper right',ncol=2)
    ax = axes[2]
    valid = t<=END+1e-12
    ax.plot(t[valid],y[valid],color=BLACK,lw=1.7,label='Simulation')
    if overlay:
        ax.plot(*d['ref3c'].T,'o',mec=BLUE,mfc='none',ms=4,label='Paper readings')
    ax.set(xlim=(0,.02025),ylim=(0,max(.065,1.10*np.nanmax(y[valid]))),xlabel='t',ylabel=r'$\lambda$')
    ax.set_title('(c)    Domain length after the peak',loc='left')
    ax.set_xticks(np.arange(0,.0201,.004))
    ax.legend(loc='upper left',ncol=2)
    ins = ax.inset_axes([.56,.155,.4,.30] if not alt else [.56,.18,.4,.39])
    ft = np.geomspace(tr,END,201)
    fy = np.interp(ft,t,y)
    fit = np.polyfit(np.log(ft),np.log(fy),1)
    ins.loglog(ft,fy,color=BLACK,lw=1.1)
    ins.loglog(ft,np.exp(np.polyval(fit,np.log(ft))),'--',color=RED,lw=1.4)
    ins.text(.05,.80,rf'$\alpha={fit[0]:.4f}$',transform=ins.transAxes,fontsize=9)
    ins.tick_params(which='both',labelsize=8)
    ins.set_yticks([.03,.05] if alt else [.03,.06,.09])
    ins.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ins.tick_params(which='minor',labelleft=False)
    save(fig,dest,'Fig03'+('_test' if alt else '')+('_overlay' if overlay else ''))


def sensitivity(results, targets, dest, number, mode, view='overlay'):
    """Fig. 5 can be read one source at a time, on identical axes."""
    if view not in ('paper','simulation','overlay'):
        raise ValueError(view)
    split = number == 5
    params = [('t_tr',r'$t_{\rm tr}$'),('lambda_D',r'$\lambda_D$')] if split else [
              ('alpha',r'$\alpha$  /  '+('Euler' if mode=='E' else 'crossings')),
              ('alpha_F',r'$\alpha$  /  Fourier')]
    title = 'Transition time and length' if split else 'Coarsening exponents'
    peak = 'Euler peak' if mode=='E' else 'P peak test'
    subtitle = {'paper':'Digitized paper values','simulation':'Simulation  ·  '+peak,
                'overlay':'Paper and simulation  ·  '+peak}[view] if split else peak
    fig,axes = plt.subplots(2,1,figsize=(9,8.5),layout='constrained')
    fig.suptitle(f'Fig. {number}    /    '+title+'    ·    '+subtitle)
    for j,(k,label) in enumerate(params):
        ax = axes[j]
        for i,(axis,values) in enumerate(GRID.items()):
            x = np.array(values)/getattr(BASE,axis)
            paper = [targets[axis,v][k] for v in values]
            y,sd,_ = np.array([results[axis,v,mode][k] for v in values]).T
            color,mark = COLORS[i],'os^Dv'[i]
            if view=='paper':
                ax.plot(x,paper,ls='-',color=color,marker=mark,mfc='white',
                        ms=6,lw=1.45,label=SYMBOL[i])
            else:
                if view=='overlay':
                    ax.plot(x,paper,ls=':',color=color,marker=mark,mfc='white',alpha=.86,ms=6,lw=1)
                ax.errorbar(x,y,yerr=sd,color=color,marker=mark,ms=4,capsize=2,lw=1.35,label=SYMBOL[i])
        ax.set(xlabel='Parameter / reference value',ylabel=label)
        ax.set_title('('+('ab'[j])+')    '+label,loc='left')
        ax.grid(alpha=.13)
        if k=='t_tr':
            ax.set_yscale('log')
        if split:
            # Identical limits for the paper, Euler and P views allow direct comparisons.
            ax.set_ylim((6e-6,4e-3) if k=='t_tr' else (.014,.052))
        if not j:
            ax.legend(ncol=5,loc='upper right',columnspacing=1)
    foot = {'paper':'Open markers: values read from Fig. 5 of the paper',
            'simulation':'Filled markers: mean over 5 seeds     /     Error bars: ± one sample SD',
            'overlay':'Open markers: article readings     /     Filled markers: mean ± one sample SD (5 seeds)'}
    fig.supxlabel(foot[view],fontsize=10)
    suffix = '_test' if mode=='P' else ''
    if split:
        suffix += {'paper':'_paper','simulation':'','overlay':'_overlay'}[view]
    save(fig,dest,f'Fig{number:02}'+suffix)


def fig5_by_parameter(results, targets, dest, mode):
    """One parameter per row. Each pair shares x, with independent y scales by row."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogLocator, NullFormatter
    fig,grid = plt.subplots(5,2,figsize=(9,13.6),sharex='row')
    fig.subplots_adjust(left=.108,right=.978,top=.893,bottom=.06,hspace=.66,wspace=.26)
    method = 'Euler peak' if mode=='E' else 'P peak'
    fig.suptitle('Fig. 5    /    One parameter at a time    ·    '+method,y=.99)
    legend = [Line2D([],[],ls='--',color=BLACK,marker='o',mfc='white',
                     label='Paper readings',lw=1.35),
              Line2D([],[],color=BLUE,marker='o',ms=5,
                     label='Simulation, mean ± SD (5 seeds)',lw=1.6)]
    fig.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,.97),ncol=2,fontsize=11)
    names = ['Initial volume fraction','Mobility','Gradient coefficient',
             'Polymerization degree','Interaction parameter']
    for i,(axis,values) in enumerate(GRID.items()):
        x = np.array(values)/getattr(BASE,axis)
        for j,k in enumerate(['t_tr','lambda_D']):
            ax = grid[i,j]
            scale = 1e6 if j==0 else 1
            paper = np.array([targets[axis,v][k] for v in values])*scale
            y,sd,_ = np.array([results[axis,v,mode][k] for v in values]).T*scale
            ax.plot(x,paper,'o--',color=BLACK,mfc='white',ms=6,lw=1.25)
            ax.errorbar(x,y,yerr=sd,fmt='o-',color=BLUE,ms=4,capsize=2,lw=1.65)
            ax.set_title(SYMBOL[i]+'    '+names[i],loc='left',fontsize=10.5)
            if i==0:
                ax.text(.5,1.32,'Transition time' if not j else 'Decomposition length',
                        transform=ax.transAxes,ha='center',fontsize=12.5,weight='bold')
            ax.set_ylabel(r'$10^6\,t_{\rm tr}$' if not j else r'$\lambda_D$')
            if not j and axis=='chi':
                ax.set_yscale('log')
                ax.yaxis.set_major_locator(LogLocator(base=10))
                ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                ax.yaxis.set_major_locator(MaxNLocator(4))
                ax.ticklabel_format(axis='y',useOffset=False)
            ticks = {'chi':[0,2,4,6,7], 'phi0':[0,2,3,4,5,6]}
            xticks = x[ticks[axis]] if axis in ticks else x
            ax.set_xticks(xticks,labels=[f'{v:.3f}'.rstrip('0').rstrip('.') for v in xticks])
            ax.tick_params(axis='both',labelsize=9)
            ax.grid(axis='y',alpha=.17)
            ax.margins(x=.075,y=.15)
    fig.supxlabel('Parameter / reference value     ·     Each row uses its own vertical scale',
                  fontsize=10.5,y=.012)
    save(fig,dest,'Fig05'+('_test' if mode=='P' else '')+'_split')


def fig6(d, curves, dest, mode, overlay=False):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(3,2,figsize=(11,10.4),layout='constrained')
    fig.suptitle('Fig. 6    /    Growth after the transition    ·    '+('Euler peak' if mode=='E' else 'P peak test'))
    for i,axis in enumerate(GRID):
        ax = axes.flat[i]
        for j,(val,ref) in enumerate(d['ref6_'+axis]):
            color = RED if val==getattr(BASE,axis) else ['#163b61',BLUE,GREEN,'#86609f','#959122',
                                                        '#945422','#0c8fa5','#59545d'][j]
            x,y,sd = curves[axis,val,mode]
            label = f'{val*1e5:g}' if axis=='kappa' else f'{val:g}'
            ax.plot(x,y,color=color,lw=1.7 if color==RED else 1.1,label=label)
            ax.fill_between(x,y-sd,y+sd,alpha=.09,color=color)
            if overlay:
                ax.scatter(.015,ref,marker='x',color=color,s=40,zorder=5)
        if overlay and axis=='M':
            ax.plot(*d['ref6b'][::2].T,'o',ms=4,mec=BLACK,mfc='none')
        ax.set_title('('+('abcde'[i])+')    '+SYMBOL[i]+(r'  $\times 10^5$' if axis=='kappa' else ''),loc='left')
        ax.set(xlim=(0,.02),xlabel=r'$t-t_{\rm tr}$',ylabel=r'$\lambda-\lambda_D$')
        ax.set_xticks(np.arange(0,.0201,.005))
        ax.legend(loc='upper left',ncol=3,columnspacing=.9,handlelength=1.25,fontsize=8)
        ax.grid(alpha=.12)
        # Use the same range with and without the paper markers.
        lo,hi = ax.get_ylim()
        ax.set_ylim(min(0.,lo),max(hi,max(d['ref6_'+axis][:,1])*1.05)*1.32)
    ax = axes.flat[5]
    ax.set_axis_off()
    handles = [Line2D([],[],color=RED,lw=2,label='Reference settings, simulated'),
               Patch(facecolor=BLUE,alpha=.17,label='± one sample SD across 5 seeds')]
    if overlay:
        handles.extend([Line2D([],[],color=BLACK,marker='x',ms=8,ls='none',
                               label='Paper at elapsed time 0.015 (a–e)'),
                        Line2D([],[],color=BLACK,marker='o',mfc='none',ms=7,ls='none',
                               label='Paper curve for M = 1 (b only)')])
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(.02,.98),fontsize=11,
              labelspacing=1.0,title='Simulation and paper' if overlay else 'Simulation',
              title_fontsize=12,alignment='left')
    ax.text(.05,.19,'Time starts at each run’s peak.\nA line ends when any seed loses its valid length.',
            transform=ax.transAxes,va='top',fontsize=10,linespacing=1.45)
    save(fig,dest,'Fig06'+('_test' if mode=='P' else '')+('_overlay' if overlay else ''))


def ring_plot(results,targets,dest):
    fig,axes = plt.subplots(2,1,figsize=(9,7.5),layout='constrained')
    fig.suptitle('Fig. 7b    /    Fourier exponent with equal weight per shell')
    for ax,mode in zip(axes,('E','P')):
        for i,(axis,values) in enumerate(GRID.items()):
            x = np.array(values)/getattr(BASE,axis)
            y,sd,_ = np.array([results[axis,v,mode]['ring'] for v in values]).T
            color,mark = COLORS[i],'os^Dv'[i]
            ax.plot(x,[targets[axis,v]['alpha_F'] for v in values],ls=':',color=color,
                    marker=mark,mfc='white',alpha=.8,ms=6,lw=1)
            ax.errorbar(x,y,yerr=sd,color=color,marker=mark,ms=4,capsize=2,lw=1.35,label=SYMBOL[i])
        ax.set(xlabel='Parameter / reference value',ylabel='Fourier exponent')
        ax.set_title(('Euler' if mode=='E' else 'Crossing count')+' peak as fit start',loc='left')
        ax.grid(axis='y',alpha=.2)
        ax.set_ylim(.21,.40)
    axes[0].legend(ncol=5,loc='upper right',columnspacing=1)
    fig.supxlabel('Open markers: article readings     /     Filled markers: mean ± one sample SD (5 seeds)',fontsize=10)
    save(fig,dest,'Fig07_ring')


def fig8(d,dest,tag):
    """Matched S9 inputs, two separate training configurations."""
    a,b = (d['s9_'+k] for k in 'ab')
    u,v = (d['s9_'+tag+'_'+k] for k in 'ab')
    hist = d['s9_history_'+tag]
    np.testing.assert_allclose([np.mean((u-a)**2),np.mean((v-b)**2)],hist[-1,2:4])
    fig,axes = plt.subplots(1,3,figsize=(11,4.3),layout='constrained')
    fig.suptitle('Fig. 8    /    t = 0.012    ·    '+('6 × 128' if tag=='full' else '4 × 32')+
                 f'    ·    {int(hist[-1,0]):,} epochs    ·    partial training')
    for ax,field,title in zip(axes[:2],[a,u],['(a)    Input decoded from S9','(b)    PINN output']):
        im = ax.imshow(field,cmap='YlGnBu',vmin=0,vmax=1,interpolation='nearest')
        ax.set_title(title)
    ax = axes[-1]
    ax.set_title('(c)    Prediction minus input')
    delta = ax.imshow(u-a,cmap='RdBu_r',vmin=-1,vmax=1,interpolation='nearest')
    for ax in axes:
        ax.set(xticks=[],yticks=[])
    fig.colorbar(im,ax=axes[:2],shrink=.82,pad=.035,orientation='horizontal',aspect=40,label=r'$\phi$')
    fig.colorbar(delta,ax=axes[2],shrink=.85,pad=.035,orientation='horizontal',aspect=20,label='Signed error')
    save(fig,dest,'Fig08'+('_test' if tag=='small' else ''))


def fig9(d,dest,tag):
    """The two V4 experiments use the same synthetic input pair, unlike the S9 runs."""
    fig,axes = plt.subplots(1,3,figsize=(11,3.9),layout='constrained')
    small = tag=='small'
    fig.suptitle('Fig. 9    /    Synthetic inputs    ·    '+('4 × 32, 20,000 epochs' if small else '6 × 128, first 3 epochs only'))
    for i,(key,lab,expected,ref) in enumerate([('chi',r'$\chi_{\rm FH}$',4,3.83),
            ('inv_mp',r'$1/m_p$',1,1.06),('kappa',r'$|\kappa|$',7.63e-5,7.39e-5)]):
        ax = axes[i]
        t,y = d[tag+'_'+key].T
        if i==2:
            y = np.abs(y)
            ax.set_yscale('log')
        ax.plot(t,y,color=BLACK,lw=1.6,marker=None if small else 'o',ms=4)
        ax.axhline(expected,color=RED,ls='--',lw=1.25)
        ax.axhline(ref,color=BLUE,ls=':',lw=1.25)
        ax.set_title('('+('abc'[i])+')    '+lab+'    '+f'{y[-1]:.5g}',loc='left')
        ax.set_xlabel('Training epoch')
        ax.set_xlim(0,t[-1])
        ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
        ax.grid(axis='y',alpha=.15)
    fig.supxlabel('Black: recorded estimates      /      Red: input parameter      /      Blue: published final estimate',fontsize=10)
    save(fig,dest,'Fig09'+('_test' if small else ''))


def regression(table):
    t0,t1,l0,l1,printed_chi,pct = table.T
    exp = np.exp((l1-l0)/l0)
    return exp/((l0+l1)/2),pct/100,exp,4*(1-pct/100),printed_chi,np.isclose(t1-t0,.0008)


def fig10(d,dest,annotated=False):
    x,y,z,w,rounded,valid = regression(d['s2_table'])
    fig,axes = plt.subplots(1,2,figsize=(10.6,4.55),layout='constrained')
    fig.suptitle('Fig. 10    /    Regression from the 9 published rows of Table S2')
    for i,(a,b,xlab,ylab) in enumerate([(x,y,r'$e^{\Delta\lambda/\lambda_0}/\lambda_{\rm avg}$',
              r'$1-\chi_{\rm pd}/\chi_{\rm ex}$'),(z,w,r'$e^{\Delta\lambda/\lambda_0}$',r'$\chi_{\rm pd}$')]):
        fit = np.polyfit(a,b,1)
        r2 = 1-np.sum((np.polyval(fit,a)-b)**2)/np.sum((b-b.mean())**2)
        ax = axes[i]
        xx = np.linspace(1 if i else a.min(),a.max(),101)
        ax.plot(xx,np.polyval(fit,xx),color=BLACK,lw=1.5)
        # Keep all nine rows in both fits. The time-column flag affects display only.
        if annotated:
            ax.scatter(a[valid],b[valid],s=32,color=BLUE,zorder=5)
            ax.scatter(a[~valid],b[~valid],marker='D',s=55,facecolors='white',edgecolors=RED,
                       linewidths=1.5,zorder=6)
            for k in np.flatnonzero(~valid):
                ax.annotate(f'Row {k+1}',xy=(a[k],b[k]),xytext=(54,-14 if i else 8),
                            textcoords='offset points',color=RED,fontsize=10,
                            arrowprops=dict(arrowstyle='-',color=RED,shrinkB=6))
        else:
            ax.scatter(a,b,s=32,color=BLUE,zorder=5)
        ax.set(xlabel=xlab,ylabel=ylab)
        ax.set_title('('+('ab'[i])+')    '+('Extrapolation' if i else 'Relative error')+rf'    $R^2={r2:.4f}$',loc='left')
        if i:
            intercept = np.polyval(fit,1)
            ax.axhline(intercept,color=RED,ls='-.',lw=1.2)
            ax.text(.97,.87,f'x = 1:  {intercept:.4f}',color=RED,ha='right',transform=ax.transAxes)
            if not annotated:
                print('Fig10: all, rounded, consistent',intercept,
                      np.polyval(np.polyfit(z,rounded,1),1),
                      np.polyval(np.polyfit(z[valid],w[valid],1),1))
        ax.grid(alpha=.15)
    if annotated:
        fig.supxlabel('Open diamond: printed time interval differs from 0.0008. All 9 rows are fitted.',fontsize=10)
    save(fig,dest,'Fig10'+('_annotated' if annotated else ''))


def panel_tables(d, dest):
    """Save the numerical checks behind the text, separately from parameter sweeps."""
    with (dest/'paper_panels.csv').open('w',encoding='utf-8',newline='') as f:
        write = csv.writer(f, lineterminator='\n').writerow
        write(['figure','condition','metric','reference','baseline','variant'])
        for num, phis, times in [(2,[.4],TIMES),(4,[.26,.45,.5],(800,12000))]:
            for phi in phis:
                for stamp in times:
                    name = 'base' if num==2 else 'phi0_'+str(phi)
                    arrays = [d[f'f{num}_{phi}_{stamp}']] + [
                        d[sample_key(name,42,fine)+'_u'+str(stamp)] for fine in (False,True)]
                    row = [num, f'phi={phi} t={stamp/1e6:g}']
                    write(row+['mean']+[a.mean(dtype=float) for a in arrays])
                    write(row+['std']+[a.std(dtype=float) for a in arrays])
                    masks = [a>=phi+.01 for a in arrays]
                    write(row+['area_fraction']+[m.mean() for m in masks])
                    if stamp:
                        def valley(m):
                            r,_,v = s2(m)
                            return first_minimum(r,v)
                        write(row+['first_minimum']+[valley(m) for m in masks])
        for c,b in zip(d['fixed_control'][:3],d['fixed_control'][3:]):
            row = [2, f'fixed t={c[1]:g}']
            write(row+['fixed_grid_RMSE',0,c[4],b[4]])
            write(row+['E4',c[5],c[6],b[6]])
        key = sample_key('base',42)
        a = d[key]
        vals = [trajectory(d,key,m) for m in ('E','P')]
        peak = d['ref3a'][d['ref3a'][:,1].argmax()]
        for metric,value in [('t_tr',peak[0]),('lambda_D',d['ref3b'][1,1]),
                             ('alpha',.141),('alpha_F',.255),('ring',.255)]:
            write([3,'seed=42',metric,value]+[s[0][metric] for s in vals])
        signals = [a[:,1],a[:,3]/(4*np.pi)]
        write([3,'seed=42','peak_ordinate',peak[1]]+
              [np.interp(v[1][0],a[:,0],u) for v,u in zip(vals,signals)])
        for panel in ('3a','3c'):
            x,y = d['ref'+panel].T
            data = [(a[:,0],u) for u in signals] if panel=='3a' else [v[1:] for v in vals]
            write([panel,'seed=42','MAPE_pct',0]+[
                100*np.mean(abs(np.interp(x,t,u)/y-1)) for t,u in data])
        for j,ref in enumerate((.33,.37)):
            field = 'ab'[j]
            write([8,'S9 '+field,'100_MSE',ref]+[100*np.mean(
                (d['s9_'+tag+'_'+field]-d['s9_'+field])**2,dtype=float)
                for tag in ('full','small')])
        for param,ref in [('chi',3.83),('inv_mp',1.06),('kappa',7.39e-5)]:
            write([9,'synthetic',param,ref,d['probe_'+param][-1,1],d['small_'+param][-1,1]])
        x,y,z,w,printed,keep = regression(d['s2_table'])
        fit = np.polyval(np.polyfit(z,w,1),1)
        for tag,t,u in [('printed',z,printed),('8 rows',z[keep],w[keep])]:
            write([10,tag,'estimate_at_X1',3.893,fit,np.polyval(np.polyfit(t,u,1),1)])
    with (dest/'paper_table_s2.csv').open('w',encoding='utf8',newline='') as file:
        np.savetxt(file,d['s2_table'],delimiter=',',fmt='%.8g',
                   header='t0,t1,lambda0,lambda1,chi_printed,error_percent',comments='')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dest',type=Path,default=ROOT/'out'/'article')
    parser.add_argument('--forward',type=Path,help='substitute optional reruns by file name')
    args = parser.parse_args()
    dest = args.dest
    dest.mkdir(exist_ok=True,parents=True)
    d = load_data(args.forward)
    results,curves = sweep(d)
    targets = comparisons(d,results,dest)
    panel_tables(d,dest)
    for number in (2,4):
        fields(d,dest,number)
        fields(d,dest,number,True)
    sensitivity(results,targets,dest,5,'E','paper')
    for mode in ('E','P'):
        for overlay in (False,True):
            fig3(d,dest,mode,overlay)
            fig6(d,curves,dest,mode,overlay)
        for view in ('simulation','overlay'):
            sensitivity(results,targets,dest,5,mode,view)
        fig5_by_parameter(results,targets,dest,mode)
        sensitivity(results,targets,dest,7,mode)
    ring_plot(results,targets,dest)
    fig8(d,dest,'full')
    fig8(d,dest,'small')
    fig9(d,dest,'probe')
    fig9(d,dest,'small')
    fig10(d,dest)
    fig10(d,dest,annotated=True)
    print('Output:',dest)


if __name__=='__main__':
    main()
