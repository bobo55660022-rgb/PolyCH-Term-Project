"""Common tangent and spinodal roots from V10."""
from fields11 import *
from scipy.optimize import brentq,least_squares
from functools import lru_cache
@lru_cache(None)
def bounds(chi,mp):
    par=replace(BASE,chi=chi,mp=mp)
    p=np.sort(np.roots([2*chi*mp,mp-1-2*chi*mp,1]))
    lo,hi=p
    def f(z):
        a,b=z
        mu=(par.density(b)-par.density(a))/(b-a)
        return np.array([par.df(a)-mu,par.df(b)-mu])
    z=least_squares(f,[.02,.98],bounds=([1e-12,hi],[lo,1-1e-12]),xtol=1e-14,ftol=1e-14,gtol=1e-14)
    a,b=z.x
    assert a<lo<hi<b and np.max(abs(f(z.x)))<1e-7
    return a,b,lo,hi
def characteristic(par,n=256):
    x=par.phi0;a,b,lo,hi=bounds(par.chi,par.mp)
    assert lo<x<hi
    ks=(np.fft.fftfreq(n)*n).astype(int)
    hist=np.bincount((ks[:,None]**2+ks[None,:]**2).ravel())[1:]
    ids=np.flatnonzero(hist)
    q2=(2*np.pi)**2*(ids+1)
    tau=par.linear_theory()[0]
    rate=par.M*q2*(2*(par.chi-par.spinodal)-par.kappa*q2)
    def var(s):return par.amplitude**2*(hist[ids]@np.exp(2*rate*tau*s))/(n*n-1)
    def hit(v):return tau*brentq(lambda s:var(s)-v,0,22)
    near=min(x-lo,hi-x)
    return dict(a=a,b=b,low=lo,high=hi,sdspin=near,sdcoex=np.sqrt((x-a)*(b-x)),
          tcut=hit(.01**2),tspin=hit(near**2),tcoex=hit((x-a)*(b-x)))
