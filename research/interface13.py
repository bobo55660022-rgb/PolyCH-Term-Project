"""Two discretizations of the weighted coarea functional and a thermodynamic diagnostic."""
from criterion13 import *
from implicit13 import TMP,title,jobs13
from scipy.integrate import cumulative_trapezoid
AREA=ROOT/'coarea13'
@lru_cache(None)
def extra(p):
    a,b,_,_=bounds(p.chi,p.mp)
    mu=(p.density(b)-p.density(a))/(b-a)
    offset=p.density(a)-mu*a
    x=np.linspace(1.e-12,1-1.e-12,32769)
    y=np.sqrt(2*p.kappa*np.maximum(0.,p.density(x)-offset-x*mu))
    integral=cumulative_trapezoid(y,x,initial=0)
    assert abs(np.interp(b,x,integral)-np.interp(a,x,integral)-gamma(p))<1e-7
    return mu,offset,x,integral
@lru_cache(None)
def multipliers(n):
    q=2*np.pi*np.fft.fftfreq(n,1/n)
    X=q[None,:n//2+1];Y=q[:,None]
    # Spectral derivatives at opposite edge midpoints keep Nyquist energy.
    return tuple(1j*v*np.exp(.5j*sign*v/n) for v in (X,Y) for sign in (1,-1))
def weighted(u,p):
    n=len(u);mu,offset,x,y=extra(p)
    W=p.density(u)-mu*u-offset
    assert W.min()>=-1.e-10
    W=np.maximum(W,0.)
    h=rfft2(u)
    G=(p.kappa/4)*sum(irfft2(f*h)**2 for f in multipliers(n))
    V=2*np.mean(np.sqrt(G*W));E=G.mean()+W.mean();gap=np.mean((np.sqrt(G)-np.sqrt(W))**2)
    assert abs(V+gap-E)<1e-12 and E>=V-1.e-12
    v=np.interp(u,x,y)
    ax=sum(np.abs(v-np.roll(v,1,i)).sum() for i in (0,1))
    di=sum(np.abs(v-np.roll(v,(1,j),(0,1))).sum() for j in (1,-1))
    C=np.pi*(ax+di/np.sqrt(2))/(8*n)
    return dict(G=G.mean(),W=W.mean(),excess=E,coarea=V,defect=gap,fraction=V/E,
                edgeEnergy=C,gamma=gamma(p),length=V/gamma(p),distance=abs(C-V)/E)
def one(job,fixed=False):
    k,j,r=job;p=CASES[k];tag=title(*job) if fixed else name(*job)
    dest=AREA/(tag+'.csv')
    if dest.is_file():return 'cached '+tag
    src=(TMP if fixed else RAW13)/(tag+'.npz')
    if not src.is_file():return 'missing '+tag
    rows=[];tic=time.monotonic()
    with np.load(src) as z:
        t=z['stats'][:,1] if fixed else z['t']
        for u,x in zip(z['u'],t):
            rows.append(dict(t=x*1e6,**weighted(u.astype(float),p)))
    save(dest,rows)
    return tag+' %.2f s'%(time.monotonic()-tic)
def candidates(g,base,p):
    t=arr(g,'t');v=arr(g,'coarea');y=arr(g,'edgeEnergy')
    assert np.allclose(t,arr(base,'t')) and np.max(abs(arr(base,'Fgrad')-arr(g,'G')))<1.e-10
    dx=np.gradient(v,t);dy=np.gradient(y,t);dh=np.gradient(arr(base,'massPair'),t)
    D=arr(base,'diss');c=arr(g,'fraction')
    a=peak(t,dx);b=peak(t,dh);q=peak(t,D)
    return dict(peak=peak(t,v),rate=a,edgePeak=peak(t,y),edgeRate=peak(t,dy),
                half=hit(t,c-.5),voteV=np.median([a,b,q]),voteEdge=np.median([b,q,peak(t,dy)]),
                gain=peak(t,np.cbrt(D*np.maximum(0,dx)*np.maximum(0,dh))),
                P=peak(t,arr(base,'P')),C=peak(t,arr(base,'C')),H=b,Q=q)
def summarize():
    data=[];results=[];summ=[]
    for k,ax,value,p in config():
        src='phi00.4' if ax=='M' else k
        label=bag(ref('57'),axis=ax,value=value)[0]
        T=label['t_tr']*1.e6;L=label['lambda_D']
        for j in NEW:
            tag=name(src,j,16 if src in FINE else 4)
            g=read(AREA/(tag+'.csv'));b=read(ARCH/(tag+'.csv'));t=arr(g,'t')
            picks=candidates(g,b,p)
            for method,tm in picks.items():
                data.append(dict(key=k,axis=ax,value=value,seed=j,ref=T,refL=L,method=method,T=tm/p.M,
                    length=np.interp(tm,t,arr(b,'ld')),atPaper=np.interp(T*p.M,t,arr(g,'fraction')),
                    atPeak=np.interp(tm,t,arr(g,'fraction')),width=100*np.max(arr(g,'distance'))))
        for method in picks:
            v=bag(data,key=k,method=method)
            m=mean(v,'T');w=mean(v,'length')
            results.append(dict(key=k,method=method,T=m,ref=T,err=mape(m,T),L=w,refL=L,errL=mape(w,L),
                                atPaper=mean(v,'atPaper'),atPeak=mean(v,'atPeak')))
    for method in picks:
        g=bag(results,method=method)
        v=[x for x in g if np.isfinite(x['err'])]
        if v:
            d=dict(method=method,n=len(v),err=mean(v,'err'),median=np.median(arr(v,'err')),worst=max(arr(v,'err')),errL=mean(v,'errL'))
            summ.append(d);print(method,len(v),*[round(d[z],3) for z in ('err','median','worst','errL')])
    put('coarea_seed',data);put('coarea_conditions',results);put('coarea_scores',summ)
if __name__=='__main__':
    AREA.mkdir(exist_ok=True)
    if 'summary' in sys.argv:summarize()
    else:
        for fixed,jobs in ((False,holdout()),(True,jobs13())):
            for job in jobs:print(one(job,fixed),flush=True)
