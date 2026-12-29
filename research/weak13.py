"""Algebraically exact change of splitting for weak quenches.
Analytic tangent at phi0 enters both sides of the Picard equations.
Double precision, fixed time step. Check proposed iterates in physical space.
"""
from implicit13 import *
def weak(job):
    tag=title(*job);path=TMP/(tag+'.npz')
    if path.is_file():return 'cached'
    k,j,r=job;p=CASES[k];assert k=='chi2.6'
    u=initial(p,j);n=len(u);dt=r*1.e-9;tau=p.linear_theory()[0]
    ticks=np.rint(tau/dt*np.arange(20,273)/20).astype(int)
    q=2*np.pi*np.fft.fftfreq(n,1/n);q2=q[:,None]**2+q[None,:n//2+1]**2
    a=dt*q2;b0=1/(p.phi0*(1-p.phi0));inv=1/(1+a*(p.kappa*q2-2*p.chi+b0));weight=a*inv
    h=rfft2(u);pred=u.copy()
    stats=[];snap=[];tic=time.monotonic();pos=nf=0;res=mass=maxit=rawerr=0.
    for index in range(1,ticks[-1]+1):
        b=h*inv;v=pred
        if not (0<v.min() and v.max()<1):v=u
        for it in range(30):
            if not (0 < v.min() and v.max() < 1):
                raise ArithmeticError((job,index,'outside (0,1)'))
            f=rfft2(np.log(v/(1-v))-b0*v)
            candidate=b-weight*f
            w=irfft2(candidate)
            err=np.max(abs(w-v))
            if it and err<=1.e-10:
                h=hv;break
            v=w;hv=candidate
        else:raise ArithmeticError((job,index,err,v.min(),v.max()))
        h[0,0]=p.phi0*n*n
        nf+=it+1;maxit=max(maxit,it+1);res=max(res,err)
        if index==ticks[pos]:
            z=irfft2((rfft2(v)-b+weight*f)/inv)
            rawerr=max(rawerr,float(np.abs(z).max()))
            mass=max(mass,abs(v.mean()-p.phi0));assert mass<1.e-8
            snap.append(v.astype('f'))
            e4,e8,ec,P,D,_=grid(v,p.phi0+.01)
            stats.append([index,index*dt,index*dt/tau,nf,0,maxit,res,rawerr,mass,ec,P,D,v.min(),v.max(),v.std()])
            pos+=1
        pred=2*v-u;u=v
        if index%10000==0:print(tag,index,ticks[-1],maxit,round(time.monotonic()-tic,1),flush=True)
    tmp=path.with_suffix('.temp.npz');np.savez(tmp,stats=stats,u=snap);tmp.replace(path)
    return tag+' ok'
if __name__=='__main__':
    TMP.mkdir(exist_ok=True)
    for i in sys.argv[1:] or ['3']:print(weak(jobs13()[int(i)]))
