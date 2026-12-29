"""Reconstruction of Fig. 2–7. Semi-implicit Fourier time integration, periodic BC."""
from pathlib import Path
from dataclasses import replace
import time
import numpy as np
from scipy.fft import rfft2, irfft2
from phase import Physics
from morphology import s2, first_minimum

BASE=Physics()
GRID=dict(phi0=[.26,.28,.32,.36,.4,.45,.5], M=[.64,.8,1.,1.25,1.56],
          kappa=[4.88e-5,6.10e-5,7.63e-5,9.54e-5,1.19e-4],
          mp=[1.,1.11,1.25,1.56,1.95], chi=[2.6,2.8,3.2,3.6,4.,4.4,5.,6.3])
SEEDS=(42,43,44,45,46)
ROOT=Path(__file__).resolve().parent/'study27'
TIMES=(0,120,520,800,5000,12000,20000)
def cases():
    yield 'base',BASE
    for name,vs in GRID.items():
        for v in vs:
            if name!='M' and v!=getattr(BASE,name):
                yield name+'_'+str(v),replace(BASE,**{name:v})

def topology(u,threshold):
    # 周期 2 x 2 格點。Q1, Q3 與對角兩點的組合給出四連通前景的 Euler 示性數。
    a=(u>=threshold).astype('u1')
    b=np.roll(a,1,1)
    pair=a+b
    count=pair+np.roll(pair,1,0)
    q1=np.count_nonzero(count==1)
    q3=np.count_nonzero(count==3)
    qd=np.count_nonzero((count==2)&(pair==1)&(a!=np.roll(a,1,0)))
    edges=np.count_nonzero(pair==1)+np.count_nonzero(a!=np.roll(a,1,0))
    return (q1-q3+2*qd)/4,q1,q3,qd,edges

def field(p,seed,n=256,res=1.,end=.02,keep=False):
    """Time in units of M*t. res=2 halves the target step for convergence tests."""
    if p.M!=1 or n%2 or res<=0:
        raise ValueError("use M=1 and rescale time, even grid and positive resolution")
    rng=np.random.default_rng(seed)
    z=rng.uniform(-1,1,(n,n))
    z-=z.mean()
    u=(p.phi0+p.amplitude*z/max(1,abs(z).max())).astype('f')
    k=(2*np.pi*np.fft.fftfreq(n,1/n))
    q2=(k[:,None]**2+k[None,:n//2+1]**2).astype('f')
    q=np.sqrt(q2)
    w=np.ones_like(q)*2
    w[:,[0,-1]]=1
    w[0,0]=0
    kq=q2*p.kappa
    op=kq-2*p.chi
    h=rfft2(u)
    dh=np.zeros_like(h)
    h[0,0]=p.phi0*n*n
    tau=p.linear_theory()[0]
    if not tau>0: raise ValueError('outside spinodal')
    snaps={}
    cuts=[i for i in TIMES if 0<i<end*1e6]+[round(end*1e6)]
    t=0.
    prev=0.
    reject=steps=0
    if keep: snaps['u0']=u.copy()
    rows=[]
    low,high=u.min(),u.max()
    def record():
        power=w*(h.real**2+h.imag**2)
        length=2*np.pi*power.sum(dtype='d')/(power*q).sum(dtype='d')
        en=p.density(u).mean(dtype='d')+.5*(kq*power).sum(dtype='d')/n**4
        chi,q1,q3,qd,edges=topology(u,p.phi0+.01)
        rows.append([t,chi,q1,q3,qd,edges,length,low,high,u.mean(dtype='d'),en,steps,reject,s])
        for j,val in enumerate([chi,q1,edges]):
            if val>best[j]:
                best[j]=val
                peak_u[j]=u.copy()
    s=0.
    peak_u=[None]*3
    best=[-np.inf]*3
    record()
    for stamp in cuts:
        stop=stamp/1e6
        while stop-t>1e-15:
            dt=min(max(tau/36,t/155)/res,1.6e-5/res,stop-t)
            if not steps: dt=min(4e-9,dt)
            # Stabilize a correction to a linear predictor. Use only accepted fields in logs.
            old_s=s
            s=.8*max(0,max(1/(p.mp*x)+1/(1-x) for x in (float(low),float(high)))-2*p.chi)
            if p.mp==1:
                f=np.log(u/(1-u))
            else:
                f=np.log(u)/p.mp-np.log1p(-u)
            force=rfft2(f,overwrite_x=True)+op*h
            for trial in range(30):
                r=min(.997,1.-4./(40.+s),dt/prev) if prev and not trial else 0.
                a=q2*dt
                delta=((min(s,old_s)*r)*dh-force)*(a/(1+a*(kq+s)))
                hn=h+delta
                hn[0,0]=p.phi0*n*n
                # Prevent growth of round-off in the redundant columns of the real FFT.
                for col in (0,-1):
                    hn[n//2+1:,col]=hn[n//2-1:0:-1,col].conj()
                un=irfft2(hn)
                lo,hi=un.min(),un.max()
                if lo>max(low*.4,1e-7) and 1-hi>max((1-high)*.4,1e-7):
                    break
                s=max(s*1.25,2.)
                dt*=.5
                reject+=1
            else:
                raise FloatingPointError((p,t,dt,lo,hi))
            steps+=1
            u,h,dh,low,high,prev=un,hn,delta,lo,hi,dt
            t+=dt
            if stop-t<1e-15:
                t=stop
            if steps>9000*res or reject>5000*res: raise FloatingPointError((steps,t,dt,lo,hi))
            if t==stop or t-rows[-1][0]>=max(.08*tau,t/40):
                record()
        if keep: snaps['u'+str(stamp)]=u.copy()
    mat=np.array(rows)
    peaks=[]
    for j,idx in enumerate([1,2,5]):
        r,_,ac=s2(peak_u[j]>=p.phi0+.01)
        ld=first_minimum(r,ac)
        i=int(mat[:,idx].argmax())
        peaks.append([i,mat[i,0],mat[i,idx],ld])
        snaps['mask'+str(j)]=np.packbits(peak_u[j]>=p.phi0+.01)
    return dict(series=mat,peaks=np.array(peaks),n=n,seed=seed,res=res,**snaps)

COLS='t,euler,Q1,Q3,Qd,perimeter,lambda_F,minimum,maximum,mean,energy,steps,rejections,S'.split(',')

def report(x):
    m=x['series']
    i=int(x['peaks'][2,0])
    a=m[i:]
    def fit(y):return np.polyfit(np.log(a[:,0]),np.log(y),1)[0]
    return 'steps %d, rejected %d, bounds %.5f/%.5f, dE+ %.1g, rises %d, S %.0f, alpha(F,L) %.4f %.4f, final %.4f'%(m[-1,11],m[-1,12],m[:,7].min(),m[:,8].max(),np.diff(m[:,10]).max(),(np.diff(m[:,10])>1e-6).sum(),m[:,13].max(),fit(a[:,6]),fit(a[:,5]**-.5),m[-1,6])
