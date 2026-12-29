"""Periodic four-neighbour cubical superlevels. Pair H0 by elder rule.
One unbounded bar is left out of persistence sums. Diagonal ambiguity
for Euler is independently checked with a bilinear saddle decider.
"""
import numpy as np
from numba import njit
@njit(cache=True)
def root(a,x):
    while a[x]!=x:
        a[x]=a[a[x]]
        x=a[x]
    return x
@njit(cache=True)
def pairs(field,cut):
    n=field.shape[0];N=n*n
    v=field.ravel()
    order=np.argsort(v)
    links=np.full(N,-1,dtype=np.int32)
    bars=np.empty((N,2))
    m=0;components=0;seen=0;chi=0;births=0;died=0;edges=0;fills=0
    for i in range(N-1,-1,-1):
        a=order[i];y=a//n;x=a%n
        r=y*n+(x+1)%n;l=y*n+(x-1)%n
        h=((y-1)%n)*n;d=((y+1)%n)*n
        s0=links[r]!=-1;s1=links[l]!=-1;s2=links[h+x]!=-1;s3=links[d+x]!=-1
        if v[a]>=cut:
            seen+=1;components+=1
            edges+=int(s0)+int(s1)+int(s2)+int(s3)
            fills+=(int(s0 and s2 and links[h+(x+1)%n]!=-1)+int(s1 and s2 and links[h+(x-1)%n]!=-1)
                   +int(s0 and s3 and links[d+(x+1)%n]!=-1)+int(s1 and s3 and links[d+(x-1)%n]!=-1))
        links[a]=a
        ra=a
        for nb in (l,r,h+x,d+x):
            if links[nb]<0:continue
            rb=root(links,nb)
            if rb==ra:continue
            if v[ra]<v[rb] or (v[ra]==v[rb] and ra<rb):ra,rb=rb,ra
            links[rb]=ra
            if v[a]>=cut:components-=1
            if v[rb]>v[a]:
                bars[m,0]=v[rb];bars[m,1]=v[a];m+=1
                if v[rb]>=cut:births+=1
                if v[a]>=cut:died+=1
    births+=int(v[order[-1]]>=cut)
    chi=seen-edges+fills
    assert births-died==components
    return bars[:m].copy(),components,components-chi+int(seen==N),chi,births,died
@njit(cache=True)
def grid(u,cut):
    n=len(u)
    q=0;diags=0;conn=0;P=0;D=0.;V=0.
    for i in range(n):
        for j in range(n):
            x=u[i,j]-cut;y=u[i,(j+1)%n]-cut;z=u[(i+1)%n,j]-cut;w=u[(i+1)%n,(j+1)%n]-cut
            a=x>=0;b=y>=0;c=z>=0;d=w>=0
            m=int(a)+int(b)+int(c)+int(d)
            if m==1:q+=1
            if m==3:q-=1
            if m==2 and a==d and b==c:
                diags+=1
                if (a and x*w>y*z) or (b and x*w<y*z):conn+=1
            if a!=b:P+=1;D+=abs(x-y)
            if a!=c:P+=1;D+=abs(x-z)
            V+=abs(x-y)+abs(x-z)
    return (q+2*diags)//4,(q-2*diags)//4,(q+2*diags)//4-conn,P,D,V
def persistence(u,cut,span):
    # Superlevel and sublevel H0 are computed separately, neither is a proxy for all of H1.
    b,b0,b1,chi,born,merged=pairs(u,cut)
    c,*_=pairs(-u,-cut)
    rich=(b[:,0]-b[:,1])/span
    poor=(c[:,0]-c[:,1])/span
    h=np.r_[rich,poor]
    return dict(b0=b0,b1=b1,chi4=chi,born=born,merged=merged,h0count=len(b),
        massR=rich.sum(),massB=poor.sum(),massPair=h.sum(),landSq=(h@h)/4,
        cnt10=np.sum(h>=.1),cnt25=np.sum(h>=.25),cnt50=np.sum(h>=.5),cnt75=np.sum(h>=.75),
        active25=np.sum((b[:,0]>=cut)&(b[:,1]<cut)&(rich>=.25)))
def test():
    from morphology import euler
    from scipy.ndimage import label
    u=np.zeros((10,10));u[2,2]=.8;u[2,3]=.3;u[2,4]=.6
    bars,b0,b1,c,up,down=pairs(u,.4)
    assert np.allclose(bars,[[.6,.3]]) and (b0,b1,c)==(2,0,2)
    assert pairs(u,.3)[1:4]==(1,0,1)
    u[:]=0;u[3,:]=1
    assert pairs(u,.5)[1:4]==(1,1,0)
    assert pairs(u,-1.)[1:4]==(1,2,0)
    assert pairs(u,2.)[1:4]==(0,0,0)
    u[:]=0;u[2:7,2:7]=1;u[3:6,3:6]=0
    assert pairs(u,.5)[1:4]==(1,1,0)
    rng=np.random.default_rng(23)
    for _ in range(50):
        u=rng.integers(0,12,size=(20,20)).astype(float)
        cut=rng.integers(1,12)
        v=pairs(u,cut)
        assert v[3]==euler(u>=cut)==grid(u,cut)[0]
        assert v[1]==v[4]-v[5] and v[2]>=0
        raw=u.copy();raw[[0,-1],:]=0;raw[:,[0,-1]]=0
        assert pairs(raw,cut)[1]==label(raw>=cut)[1]
        z=np.roll(u,4,1)
        assert np.allclose(np.sort(np.diff(v[0],axis=1).ravel()),np.sort(np.diff(pairs(z,cut)[0],axis=1).ravel()))
    print('Periodic topology checks passed')
if __name__=='__main__':test()
