"""Independent 2-D constant mobility Cahn-Hilliard reconstruction for Fig. 2-7.
Time evolution never reads a published curve, reference coordinate or PDF.
"""
from pathlib import Path
from dataclasses import replace
import numpy as np
from scipy.fft import rfft2,irfft2
from research.phase import Physics
from research.morphology import s2, first_minimum
ROOT=Path(__file__).resolve().parent
BASE=Physics()
GRID=dict(phi0=[.26,.28,.32,.36,.4,.45,.5], M=[.64,.8,1.,1.25,1.56],
          kappa=[4.88e-5,6.10e-5,7.63e-5,9.54e-5,1.19e-4],
          mp=[1.,1.11,1.25,1.56,1.95], chi=[2.6,2.8,3.2,3.6,4.,4.4,5.,6.3])
SEEDS=(42,43,44,45,46)
def cases():
    yield 'base',BASE
    for name,vs in GRID.items():
        for v in vs:
            if name!='M' and v!=getattr(BASE,name):
                yield name+'_'+str(v),replace(BASE,**{name:v})

TIMES=(0,40,80,120,160,200,240,320,400,520,800,1600,3200,5000,8000,12000,16000,20000)
COLS='t,E4,E8,edges,Crofton,Lfft,Lrad,min_phi,max_phi,mean,energy,steps,reject,S,sigma,Ls2'.split(',')
def measure_geometry(m):
    a=np.roll(m,1,0)
    b=np.roll(m,1,1)
    c=np.roll(a,1,1)
    blocks=a.astype(np.uint8)+m+b+c
    diag=np.count_nonzero((blocks==2)&(m==c)&(a==b))
    diff=np.count_nonzero(blocks==1)-np.count_nonzero(blocks==3)
    ax=np.count_nonzero(m!=a)+np.count_nonzero(m!=b)
    ob=np.count_nonzero(m!=c)+np.count_nonzero(a!=b)
    return (diff+2*diag)/4,(diff-2*diag)/4,ax,np.pi*(ax+ob/np.sqrt(2.))/8
def min_ac(m):
    if not m.any():return np.nan
    r,_,z=s2(m)
    return first_minimum(r,z)

def integrate(p,seed,res=1.,end=.02,keep=False,n=256,noise='gaussian',initial=None):
    if p.M!=1 or n%2 or res<=0 or p.ms!=1:raise ValueError('Even periodic grid, M and ms equal to 1')
    rng=np.random.default_rng(seed)
    z=rng.standard_normal((n,n)) if noise=='gaussian' else rng.uniform(-1.,1.,(n,n))
    z-=z.mean()
    z/=z.std() if noise=='gaussian' else max(1,abs(z).max())
    u=(p.phi0+p.amplitude*z).astype('f') if initial is None else np.array(initial,dtype='f')
    if u.shape!=(n,n) or not 0<u.min()<=u.max()<1 or abs(u.mean(dtype='d')-p.phi0)>1e-6:
        raise ValueError('Bad initial composition or shape')
    k=2*np.pi*np.fft.fftfreq(n,1/n)
    q2=(k[:,None]**2+k[None,:n//2+1]**2).astype('f')
    q=np.sqrt(q2)
    w=np.full_like(q,2.)
    w[:,[0,-1]]=1.
    w[0,0]=0
    bins=np.rint(q/(2*np.pi)).astype(int)
    nbin=np.bincount(bins.ravel(),weights=w.ravel())
    nbin[0]=1
    rw=(1/nbin[bins]).astype('f')
    kq=q2*p.kappa
    op=kq-2*p.chi
    h=rfft2(u)
    dh=np.zeros_like(h)
    h[0,0]=p.phi0*n*n
    tau=p.linear_theory()[0]
    if not tau>0: raise ValueError('outside spinodal')
    snaps={}
    cuts=sorted(set([i for i in TIMES if 0<i<end*1e6]+[round(end*1e6)]))
    t=prev=0.
    reject=steps=0
    if keep: snaps['u0']=u.copy()
    rows=[]
    low,high=u.min(),u.max()
    best=[-np.inf]*3
    masks=[None]*3
    def record():
        power=w*(h.real*h.real+h.imag*h.imag)
        sm=power.sum(dtype='d')
        lf=2*np.pi*sm/(power*q).sum(dtype='d')
        rad=power*rw
        lr=2*np.pi*rad.sum(dtype='d')/(rad*q).sum(dtype='d')
        en=p.density(u).mean(dtype='d')+.5*(kq*power).sum(dtype='d')/n**4
        m=u>=p.phi0+.01
        e4,e8,edges,cr=measure_geometry(m)
        # Use S2 in the early phase and at each exact output time.
        ld=min_ac(m) if (1.7*tau<t<12*tau or (t>0 and abs(t*1e6-round(t*1e6))<1e-8)) else np.nan
        rows.append([t,e4,e8,edges,cr,lf,lr,low,high,u.mean(dtype='d'),en,steps,reject,s,np.sqrt(sm)/n**2,ld])
        # Exclude the high-frequency transients at t=0 from the growth-stage test.
        if t>=tau:
            for j,val in enumerate([e4,edges,cr]):
                if val>best[j]:
                    best[j]=val
                    masks[j]=m
                    snaps['tpeak'+str(j)]=t
    s=0.
    record()
    # ETD1 split around the homogeneous mixture for the linear spinodal regime.
    lin=1/(p.mp*p.phi0)+1/(1-p.phi0)
    linop=op+lin
    early=True
    for stamp in cuts:
        stop=stamp/1e6
        while stop-t>1e-15:
            if early and (low<=p.phi0-.1 or high>=p.phi0+.1):
                early=False
            dt=min(max(tau/36,t/160)/res,1.6e-5/res,stop-t)
            if not steps:dt=min(dt,4e-9)
            if p.mp==1:
                f=np.log(u/(1-u))
            else:
                f=np.log(u)/p.mp-np.log1p(-u)
            force=rfft2(f,overwrite_x=True)+op*h
            old_s=s
            if not early:
                curv=max(0,max(1/(p.mp*x)+1/(1-x) for x in (float(low),float(high)))-2*p.chi)
                s=.8*curv
            for trial in range(32):
                a=q2*dt
                if early:
                    with np.errstate(invalid='ignore',divide='ignore'):
                        weight=np.expm1(-a*linop)/linop
                    weight[linop==0]=-a[linop==0]
                    delta=weight*force
                else:
                    # Stabilize the second difference. Predict only from accepted steps.
                    r=min(.997,1.-4./(40.+s),dt/prev) if prev and not trial else 0.
                    delta=((min(s,old_s)*r)*dh-force)*(a/(1+a*(kq+s)))
                hn=h+delta
                hn[0,0]=p.phi0*n*n
                for col in (0,-1):
                    hn[n//2+1:,col]=hn[n//2-1:0:-1,col].conj()
                un=irfft2(hn)
                lo,hi=un.min(),un.max()
                if lo>max(low*.4,1e-7) and 1-hi>max((1-high)*.4,1e-7):break
                s=max(s*1.25,2.)
                dt*=.5
                reject+=1
            else:raise FloatingPointError((p,t,dt,lo,hi))
            steps+=1
            u,h,dh,low,high,prev=un,hn,delta,lo,hi,dt
            t+=dt
            if stop-t<1e-15:t=stop
            if steps>16000*res or reject>12000*res: raise FloatingPointError((steps,t,dt,lo,hi))
            if t==stop or t-rows[-1][0]>=max(.09*tau,t/40):record()
        if keep:snaps['u'+str(stamp)]=u.copy()
    a=np.asarray(rows)
    for j,m in enumerate(masks):
        if m is None:raise ArithmeticError('end before first eligible measurement')
        snaps['peakmask'+str(j)]=np.packbits(m)
        snaps['peakld'+str(j)]=min_ac(m)
    return dict(series=a,n=n,seed=seed,res=res,noise=noise,tau=tau,**snaps)

def compute(name, seed, fine=False):
    """Match the V3 figure series. The refinement factor scales target steps."""
    p = dict(cases())[name]
    scale = 5. if fine else {'chi_5.0':3.,'chi_6.3':5.,'mp_1.56':3.,'mp_1.95':5.}.get(name,1.)
    return integrate(p, seed, res=scale, end=.0312 if name=='base' else .02,
                     keep=seed==42 and (name=='base' or p.phi0 in (.26,.45,.5)))


def sample_key(name, seed, fine=False):
    return ('fine_' if fine else 'run_') + name + '_' + str(seed)


def collect(result, name, seed, fine=False):
    """Keep observables, peak-length estimates and only the fields required for plotting."""
    key = sample_key(name, seed, fine)
    data = {key:result['series'][:, :7], key+'_meta':np.array(
        [result['tau'],result['peakld0'],result['peakld1']])}
    if seed==42 and (name=='base' or name.startswith('phi0_') and name in
                     ('phi0_0.26','phi0_0.45','phi0_0.5')):
        for stamp in ((0,120,520,5000) if name=='base' else (800,12000)):
            data[key+'_u'+str(stamp)] = result['u'+str(stamp)]
    return data


def jobs():
    for name, _ in cases():
        for seed in SEEDS:
            yield name, seed, False
    for name in ('base','phi0_0.26','phi0_0.45','phi0_0.5'):
        yield name, 42, True


def rerun(all_cases=False):
    """Recompute a baseline or the entire forward set without overwriting the archive."""
    folder = ROOT/'out'/'forward'
    folder.mkdir(exist_ok=True, parents=True)
    for job in (jobs() if all_cases else [('base',42,False)]):
        path = folder/(sample_key(*job)+'.npz')
        fields = compute(*job)
        np.savez_compressed(path, **collect(fields,*job))
        print(path, flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--all', action='store_true', help='rerun all 114 forward trajectories')
    rerun(parser.parse_args().all)
