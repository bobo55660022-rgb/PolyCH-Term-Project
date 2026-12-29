"""Reused geometry, Morse index and energy routines from V11."""
from numba import njit
from fields11 import *
from topo11 import grid,persistence
from thermo11 import bounds
from morphology import first_minimum,s2,rings
from scipy.fft import rfft2
from functools import lru_cache
@lru_cache(None)
def quad(n):
    k2=rings(n)[2][:,:n//2+1]**2
    w=np.full(k2.shape,2./n**4);w[:,[0,-1]]*=.5
    return k2,w
def quantities(u,p):
    k2,w=quad(len(u))
    h=rfft2(u)
    bulk=p.density(u).mean()
    inter=.5*p.kappa*np.sum(w*k2*abs(h)**2)
    muh=rfft2(p.df(u))+p.kappa*k2*h
    diss=p.M*np.sum(w*k2*abs(muh)**2)
    return bulk,inter,diss
@njit(cache=True)
def flips(a,b,level):
    n=len(a);N=n*n
    state=a>=level
    ids=np.empty(N,np.int64);frac=np.empty(N);num=0
    for i in range(n):
        for j in range(n):
            if state[i,j]!=(b[i,j]>=level):
                ids[num]=i*n+j;frac[num]=(level-a[i,j])/(b[i,j]-a[i,j]);num+=1
    order=np.argsort(frac[:num])
    born=died=hole_open=hole_close=splus=sminus=ties=regular=0
    for ii in range(num):
        h=order[ii];x=ids[h]//n;y=ids[h]%n
        if ii>0 and frac[h]==frac[order[ii-1]]:ties+=1
        xp=(x+1)%n;xm=(x-1)%n;yp=(y+1)%n;ym=(y-1)%n
        u=state[xm,y];d=state[xp,y];l=state[x,ym];r=state[x,yp]
        e=int(u)+int(d)+int(l)+int(r)
        f=int(u and l and state[xm,ym])+int(d and l and state[xp,ym])+int(u and r and state[xm,yp])+int(d and r and state[xp,yp])
        idx=1-e+f
        was=state[x,y];state[x,y]=not was
        if e==0:
            if was:died+=1
            else:born+=1
        elif f==4:
            if was:hole_open+=1
            else:hole_close+=1
        elif idx<0:
            if was:splus-=idx
            else:sminus-=idx
        else:
            assert idx==0
            regular+=1
    return born,died,hole_open,hole_close,splus,sminus,regular,ties,num
def budget(u,v,c):
    b,d,o,f,sp,sm,reg,ties,n=flips(u,v,c)
    return dict(born=b,died=d,opened=o,filled=f,positive_saddles=sp,negative_saddles=sm,regular=reg,ties=ties,
                moves=n,gross=b+d+o+f+sp+sm,net=b-d-o+f+sp-sm)
def unit():
    for j in range(10):
        rng=np.random.default_rng(j+808)
        u,v=rng.random((2,24,24))
        x=budget(u,v,.5);y=budget(v,u,.5)
        assert x['net']==-y['net']==grid(v,.5)[0]-grid(u,.5)[0]
        assert x['gross']==y['gross']
    print('Euler budget checks passed')
