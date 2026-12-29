"""Periodic 256^2 nonlinear backward Euler, no target coordinates enter.
Times on disk are in base dimensionless units. One trajectory per task.
"""
from fields11 import *
from scipy.fft import rfft2,irfft2
from topo11 import grid
TMP=ROOT/'raw13'
CASES13=('chi6.3','phi00.5','phi00.4','chi2.6')
def jobs13():
    jobs = [(k,112,64 if k=='chi2.6' else 4) for k in CASES13]+[('chi6.3',112,8),('chi2.6',112,32)]
    selection = ROOT/'available.txt'
    if selection.is_file():
        included = selection.read_text(encoding='utf8').splitlines()
        jobs = [j for j in jobs if title(*j) in included]
        if len(jobs) != len(included):
            raise ValueError('unknown fixed-step job')
    return jobs
def title(k,j,step):return f'{k}_s{j}_h{step}'
def initial(p,j):
    z=np.random.default_rng(j).standard_normal((256,256))
    z-=z.mean();z/=z.std()
    u=(p.phi0+p.amplitude*z).astype('f').astype(float)
    return u+p.phi0-u.mean()
def solve(job,stop=13.6,tol=1.e-10):
    key,j,step=job;dt=step*1.e-9;p=CASES[key]
    assert p.mp==p.ms==p.M==1
    tau=p.linear_theory()[0]
    ticks=np.unique(np.rint(tau/dt*np.arange(20,round(stop*20)+1)/20).astype(int))
    u=initial(p,j);n=len(u)
    q=2*np.pi*np.fft.fftfreq(n,1/n);q2=q[:,None]**2+q[None,:n//2+1]**2
    a=dt*q2;inv=1/(1+a*(p.kappa*q2-2*p.chi));W=a*inv
    assert inv.min()>0
    # Preconditioned equation: v + K logit(v) = b, K=F^-1 W F.
    # For stiff points use a diagonal approximation with the middle of the spectrum.
    c=.5*W.max();h=rfft2(u);pred=u
    stats=[];snap=[];tic=time.monotonic();pos=0;nf=hard=0;res=mass=maxit=rawerr=0.
    for index in range(1,ticks[-1]+1):
        if not 0<pred.min()<=pred.max()<1:pred=u
        b=h*inv;v=pred
        for it in range(80):
            f=rfft2(np.log(v/(1-v)),overwrite_x=True)
            w=irfft2(b-W*f,overwrite_x=True)
            d=w-v
            err=max(float(d.max()),float(-d.min()))
            if err<=tol and it>=1:
                # The returned iterate v is tested, not the raw Picard prediction.
                if simple:h=hv
                else:h=rfft2(v)
                h[0,0]=p.phi0*n*n
                break
            if it<4 and 0<w.min()<=w.max()<1:
                v=w;hv=b-W*f;simple=True
            else:
                hard+=1;simple=False
                delta=d/(1+c/(v*(1-v)))
                for damp in (1.,.5,.25,.125,.0625,.03125):
                    w=v+damp*delta
                    if 0<w.min()<=w.max()<1:break
                else:raise ArithmeticError((job,index,'outside'))
                v=w
        else:raise ArithmeticError((job,index,err,v.min(),v.max()))
        nf+=it+1;maxit=max(maxit,it+1);res=max(res,err)
        if index==ticks[pos]:
            # Recheck the unpreconditioned residual at every output in real space.
            z=irfft2((rfft2(v)-b+W*f)/inv)
            rawerr=max(rawerr,float(np.abs(z).max()))
            drift=abs(v.mean()-p.phi0);mass=max(mass,drift)
            assert drift<1.e-8
            snap.append(v.astype('f'))
            e4,e8,ec,P,D,_=grid(v,p.phi0+.01)
            stats.append([index,index*dt,index*dt/tau,nf,hard,maxit,res,rawerr,mass,ec,P,D,v.min(),v.max(),v.std()])
            pos+=1
        pred=2*v-u;u=v
        if index%15000==0:print(title(*job),index,ticks[-1],maxit,hard,round(time.monotonic()-tic,1),'s',flush=True)
    return np.array(stats),np.array(snap)
def produce(job):
    # Shift the tangent to the implicit side for the weak quench.
    # Both splittings solve the same nonlinear backward Euler equation.
    if job[0]=='chi2.6':
        from weak13 import weak
        return weak(job)
    tic=time.monotonic();path=TMP/(title(*job)+'.npz')
    if path.exists():return 'cached '+path.name
    st,u=solve(job)
    tmp=path.with_suffix('.temp.npz');np.savez(tmp,stats=st,u=u);tmp.replace(path)
    return (path.name,st[-1,:9].tolist(),round(time.monotonic()-tic,1))
if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    tasks=[jobs13()[int(i)] for i in sys.argv[1:]] if len(sys.argv)>1 else jobs13()
    batch(tasks,produce,3)
