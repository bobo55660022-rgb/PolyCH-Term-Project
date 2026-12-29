"""Independent 2-D constant mobility Cahn-Hilliard reconstruction for Fig. 2-7.
Time evolution never reads a published curve, reference coordinate or PDF.
"""
from pathlib import Path
import csv, time
import numpy as np
from scipy.fft import rfft2,irfft2
from field27 import BASE, GRID, SEEDS, cases, topology
from morphology import s2, first_minimum
ROOT=Path(__file__).resolve().parent
TIMES=() # V11 integer timestamp unit 1e-9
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
    cuts=sorted(set([i for i in TIMES if 0<i<end*1e9]+[round(end*1e9)]))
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
        ld=np.nan # V11 computes S2 from snapshots separately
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
        stop=stamp/1e9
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
def report(d):
    a=d['series']
    u=a[(a[:,0]>=d['tpeak1'])&(a[:,0]<=.020000001)]
    f=lambda y:np.polyfit(np.log(u[:,0]),np.log(y),1)[0]
    return ('steps %d ret %d E+ %.2g bounds %.5f %.5f peak %.4g L %.4g Pend %.0f F %.4g alpha %.4f %.4f %.4f'%
        (a[-1,11],a[-1,12],np.diff(a[:,10]).max(),a[:,7].min(),a[:,8].max(),d['tpeak1'],d['peakld1'],u[-1,3],u[-1,5],f(u[:,5]),f(u[:,6]),-.5*f(u[:,3])))
