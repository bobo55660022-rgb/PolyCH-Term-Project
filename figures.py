"""Generate README figures directly from a default run. No downloaded assets."""
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from experiment import ROOT, csv_read
from viewer import historical


def draw():
    f = ROOT/'out'/'demo'/'fields.npz'
    data = np.load(f)
    if not (float(data['chi'])==4 and float(data['phi'])==.4 and len(data['t'])==61):
        raise ValueError('Run main.py demo with the defaults before drawing.')
    palette = LinearSegmentedColormap.from_list('field',['#152e4b','#188987','#f7de92'])
    ink, aqua, copper = '#193746','#0d716b','#b65323'
    plt.rcParams.update({'text.color':ink,'axes.labelcolor':ink,'axes.edgecolor':'#b8cbd0',
                         'xtick.color':ink,'ytick.color':ink,'font.size':10,
                         'axes.spines.top':False,'axes.spines.right':False})
    fig = plt.figure(figsize=(11,6.4),layout='constrained')
    grid = fig.add_gridspec(2,4,height_ratios=(1.1,1))
    for j,i in enumerate([0,17,27,60]):
        ax = fig.add_subplot(grid[0,j])
        ax.imshow(data['fields'][i],cmap=palette,vmin=0,vmax=1,interpolation='nearest')
        ax.set_title('10⁶ t = %.0f'%(data['t'][i]*1e6),loc='left',color=ink)
        ax.set_axis_off()
    c = csv_read(f.with_name('curve.csv'))
    for pos,col,label,color in [(0,'edges','Interface crossings P',aqua),(2,'F','Total free energy F',copper)]:
        ax = fig.add_subplot(grid[1,pos:pos+2])
        x = 1e6*data['t']
        y = np.array([float(z[col]) for z in c])
        ax.plot(x,y,color=color,lw=2.4)
        i = int(np.argmax([float(z['edges']) for z in c]))
        ax.axvline(x[i],color=ink,ls=':',lw=1.1)
        ax.scatter([x[i]],[y[i]],color=color,zorder=4)
        ax.grid(axis='y',alpha=.23)
        ax.set(xlabel='10⁶ t',ylabel=label,xlim=(0,240))
    fig.suptitle('Spinodal decomposition   /   128 × 128      φ₀ = 0.40      χ = 4      seed 42',fontsize=15)
    fig.savefig(ROOT/'docs'/'evolution.png',dpi=145)
    plt.close(fig)

    fig,ax = plt.subplots(figsize=(10.5,4.5),layout='constrained')
    refs = historical()
    for i,(key,label,color) in enumerate([('chi','Euler peak',ink),('P','Boundary count',copper),
                                         ('edgeRate','Energy-weighted growth',aqua)]):
        xx = np.arange(len(refs))+(i-1)*.2
        ax.scatter(xx,[100*(r[key]/r['ref']-1) for r in refs.values()],
                   marker=['x','s','o'][i],label=label,color=color,s=30)
    ax.set_xticks(range(len(refs)),[x.replace('phi0','φ=').replace('chi','χ=').replace('kappa','κ=')
        .replace('mp','mp=') for x in refs],rotation=60,ha='right')
    ax.axhline(0,color=ink,lw=1)
    ax.set_ylabel('Signed time error (%)')
    ax.grid(axis='y',alpha=.25)
    ax.legend(ncol=3,loc='lower left',frameon=False,bbox_to_anchor=(0,1))
    fig.savefig(ROOT/'docs'/'comparison.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    draw()
