"""New seed holdout. Same physical units and initial perturbations as V12.
No digitized data enter simulation or event selection.
"""
from diagnose13 import *
from solver11 import measure_geometry
import fields11
from scipy.integrate import quad as integral
from scipy.fft import irfft2
ARCH=ROOT/'fresh13';RAW13=ROOT/'cache13';SAVE=ROOT/'results13'
NEW=(181,182)
TARGET=('phi00.4','phi00.5','chi6.3','chi2.6')
FINE=TARGET+('mp1.95','mp1.56','chi5.0')
def holdout():
    return [(k,j,16 if k in FINE else 4) for j in NEW for k in CASES if CASES[k].M==1]
@lru_cache(None)
def gamma(p):
    a,b,l,h=bounds(p.chi,p.mp)
    gain=lambda x:p.density(x)-p.density(a)-(x-a)*(p.density(b)-p.density(a))/(b-a)
    return integral(lambda x:np.sqrt(2*p.kappa*max(gain(x),0.)),a,b,epsabs=1.e-11)[0]
def diagnostic(u,p,t,full=False):
    n=len(u);k2,w=quad(n);q=k2
    h=rfft2(u);A=2*(p.chi-p.spinodal)
    lin=(p.kappa*q-A)*h
    mu=rfft2(p.df(u))+p.kappa*q*h
    bulk=p.density(u).mean()
    grad=.5*p.kappa*np.sum(w*q*abs(h)**2)
    D=p.M*np.sum(w*q*abs(mu)**2)
    varwork=-p.M*np.sum(w*q*(h.conj()*mu).real)
    Jlin=-p.M*np.sum(w*q*(h.conj()*lin).real)
    rateG=-p.M*p.kappa*np.sum(w*q*q*(h.conj()*mu).real)
    a,b,low,high=bounds(p.chi,p.mp)
    delta=.01;cut=p.phi0+delta
    e4,e8,e,P,weighted,TV=grid(u,cut)
    m=u>=cut;_,_,_,C=measure_geometry(m)
    geom=persistence(u,cut,b-a)
    assert geom['chi4']==e4
    rr,_,zz=s2(m);L=first_minimum(rr,zz)
    row=dict(t=t,mean=u.mean(),sd=u.std(),low=u.min(),high=u.max(),Fmix=bulk,Fgrad=grad,
           F=bulk+grad,diss=D,rateG=rateG,Jlin=Jlin,J=varwork,Jnl=varwork-Jlin,chi=e,chi4=e4,chi8=e8,
           P=P,C=C/n,D=weighted,TV=TV,b0=geom['b0'],b1=geom['b1'],massPair=geom['massPair'],
           massR=geom['massR'],massB=geom['massB'],ld=L,spin=np.mean((u<=low)|(u>=high)),
           area=m.mean(),gamma=gamma(p),relax=2*grad/(gamma(p)*C/n) if C>0 else np.nan)
    return row
def fresh(job):
    tic=time.monotonic();k,j,r=job;dest=ARCH/(name(*job)+'.csv')
    if dest.is_file():return 'cached '+dest.name
    fields11.RAW=RAW13
    fields11.generate(job)
    with np.load(RAW13/(name(*job)+'.npz')) as z:
        g=[diagnostic(u.astype(float),CASES[k],t*1.e6) for t,u in zip(z['t'],z['u'])]
        for row in g:row.update(steps=int(z['steps']),reject=int(z['reject']))
    tmp=dest.with_suffix('.tmp');save(tmp,g);tmp.replace(dest)
    return '%s %.1f s'%(dest.name,time.monotonic()-tic)
if __name__=='__main__':
    ARCH.mkdir(exist_ok=True);RAW13.mkdir(exist_ok=True)
    batch(holdout(),fresh,2)
