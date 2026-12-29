"""Weighted finite bars. New monotone transform is common to both phases.
Only use independent old fields for the retrospective seed transfer check.
"""
from interface13 import *
from topo11 import pairs
AUX=ROOT/'weighted13'
def jobs():
    for j in (*NEW,*SEEDS):
        for k,p in CASES.items():
            if p.M==1:yield k,j,16 if k in FINE else 4
def transformed(u,p):
    a,b,_,_=bounds(p.chi,p.mp)
    _,_,x,y=extra(p)
    bb=pairs(u,p.phi0+.01)[0];dd=-pairs(-u,-p.phi0-.01)[0][:,::-1]
    def feature(g):
        h=np.interp(g.ravel(),x,y).reshape(-1,2)
        return (h[:,0]-h[:,1]).sum()/gamma(p)
    rich=feature(bb);poor=feature(dd)
    direct=((bb[:,0]-bb[:,1]).sum()+(dd[:,0]-dd[:,1]).sum())/(b-a)
    v=np.interp(u,x,y)
    ax=sum(np.abs(v-np.roll(v,1,i)).sum() for i in (0,1))
    di=sum(np.abs(v-np.roll(v,(1,j),(0,1))).sum() for j in (1,-1))
    return dict(rich=rich,poor=poor,Hw=rich+poor,H0=direct,Cw=np.pi*(ax+di/np.sqrt(2))/(8*len(u)))
def compute(job):
    k,j,r=job;tag=name(*job);dest=AUX/(tag+'.csv')
    if dest.is_file():return
    src=RAW13/(tag+'.npz')
    if not src.is_file():
        fields11.RAW=RAW13;fields11.generate(job)
    p=CASES[k]
    with np.load(src) as z:
        g=[dict(t=t*1.e6,**transformed(u.astype(float),p)) for t,u in zip(z['t'],z['u'])]
    base=read((ARCH if j in NEW else DATA)/(tag+'.csv'))
    assert np.allclose(arr(g,'H0'),arr(base,'massPair')) and np.allclose(arr(g,'t'),arr(base,'t'))
    tmp=dest.with_suffix('.tmp');save(tmp,g);tmp.replace(dest)
    print(tag,flush=True)
def analyze():
    raw=[];agg=[];sm=[]
    for batch,seeds in [('new',NEW),('prior',SEEDS),('pooled',(*NEW,*SEEDS))]:
        for k,ax,v,p in config():
            goal=bag(ref('57'),axis=ax,value=v)[0]
            T=goal['t_tr']*1e6;L=goal['lambda_D']
            src='phi00.4' if p.M!=1 else k
            for j in seeds:
                tag=name(src,j,16 if src in FINE else 4)
                g=read(AUX/(tag+'.csv'));b=read((ARCH if j in NEW else DATA)/(tag+'.csv'))
                t=arr(g,'t');H=arr(g,'Hw');C=arr(g,'Cw');D=arr(b,'diss')
                if j in NEW:assert np.allclose(C,arr(read(AREA/(tag+'.csv')),'edgeEnergy'))
                th=peak(t,np.gradient(H,t));tc=peak(t,np.gradient(C,t));tq=peak(t,D)
                # An L1 consensus in log time has the same median.
                vals=dict(Hw=th,Cw=tc,Q=tq,wmedian=np.median((th,tc,tq)),P=peak(t,arr(b,'P')),
                    rich=peak(t,np.gradient(arr(g,'rich'),t)),poor=peak(t,np.gradient(arr(g,'poor'),t)),
                    Hpeak=peak(t,H),Cpeak=peak(t,C),joint=peak(t,np.cbrt(D*np.maximum(0,np.gradient(C,t))*np.maximum(0,np.gradient(H,t)))))
                for l,y in vals.items():
                    raw.append(dict(batch=batch,key=k,seed=j,method=l,T=y/p.M,L=np.interp(y,t,arr(b,'ld'))))
            for method in vals:
                u=bag(raw,batch=batch,key=k,method=method)
                a=mean(u,'T');l=mean(u,'L')
                agg.append(dict(batch=batch,key=k,method=method,ref=T,T=a,sd=np.std(arr(u,'T'),ddof=1),err=mape(a,T),
                       refL=L,L=l,errL=mape(l,L)))
        for method in vals:
            v=bag(agg,batch=batch,method=method)
            s=dict(batch=batch,method=method,n=len(v),mean=mean(v,'err'),median=np.median(arr(v,'err')),
              worst=max(arr(v,'err')),length=mean(v,'errL'),wins=int(sum(arr(v,'err')<arr(bag(agg,batch=batch,method='P'),'err'))))
            sm.append(s);print(batch,method,*[round(s[x],3) for x in ('mean','median','worst','length','wins')])
    put('weighted_seed',raw);put('weighted_condition',agg);put('weighted_summary',sm)
if __name__=='__main__':
    AUX.mkdir(exist_ok=True)
    if 'summary' not in sys.argv:
        for task in jobs():compute(task)
    analyze()
