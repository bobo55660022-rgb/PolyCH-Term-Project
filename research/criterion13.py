"""No paper times are inputs to choose(). Times are given as 10^6 t."""
from fresh13 import *
from growth12 import arr,bag,mean,mape,ref
def put(label,g):save(SAVE/(label+'.csv'),g)
def tab(label):return read(SAVE/(label+'.csv'))
def peak(t,x):
    x=np.array(x,dtype=float)
    if not np.isfinite(x).all() or x.max()<=0:return np.nan
    q=np.flatnonzero(x==x.max())
    if q[0]==0 or q[-1]==len(x)-1:return np.nan
    return t[q[0]]
def hit(t,z,gate=None):
    idx=np.flatnonzero((z[1:]>=0)&(z[:-1]<0)&(True if gate is None else gate[1:]&gate[:-1]))
    if len(idx)==0:return np.nan
    i=idx[0]
    return t[i]-z[i]*(t[i+1]-t[i])/(z[i+1]-z[i])
def choose(rows,p):
    t=arr(rows,'t');H=arr(rows,'massPair');G=arr(rows,'Fgrad');D=arr(rows,'diss')
    assert np.all(np.diff(t)>0)
    ht=np.gradient(H,t);gt=np.gradient(G,t)
    vec=[peak(t,s) for s in (ht,gt,D)]
    r=dict(H=vec[0],G=vec[1],Q=vec[2],vote=np.median(vec),first=np.min(vec),last=np.max(vec),
           simultaneous=peak(t,np.cbrt(np.maximum(0,ht)*np.maximum(0,gt)*D)))
    a,b,lo,hi=bounds(p.chi,p.mp)
    r.update(P=peak(t,arr(rows,'P')),chi=peak(t,arr(rows,'chi')),chi4=peak(t,arr(rows,'chi4')),
         bsum=peak(t,arr(rows,'b0')+arr(rows,'b1')),gradMax=peak(t,G),Hmax=peak(t,H),
         varRate=peak(t,np.gradient(arr(rows,'sd')**2,t)),weighted=peak(t,arr(rows,'D')),
         eq=hit(t,np.maximum(1.01*a-arr(rows,'low'),arr(rows,'high')-.99*b)),
         spin=hit(t,arr(rows,'sd')-min(p.phi0-lo,hi-p.phi0)),bulk=peak(t,-np.gradient(arr(rows,'Fmix'),t)))
    if 'Jlin' in rows[0]:
        lin=arr(rows,'Jlin');nl=arr(rows,'Jnl')
        r.update(half=hit(t,-nl-lin/2,lin>0),rateG=peak(t,arr(rows,'rateG')),peakJ=peak(t,arr(rows,'J')))
        v=arr(rows,'relax')
        for fraction in (.5,.8,1.):
            r['relax%d'%round(100*fraction)]=hit(t,v-fraction,np.isfinite(v)&(t>=vec[-1]))
    return r
def old_cases():
    for k in CASES:
        p=CASES[k];src='phi00.4' if p.M!=1 else k
        for j in SEEDS:
            r=16 if src in FINE else 4
            yield 'previous',k,j,r,read(DATA/(name(src,j,r)+'.csv'))
def new_cases():
    for k in CASES:
        p=CASES[k];src='phi00.4' if p.M!=1 else k
        for j in NEW:
            r=16 if src in FINE else 4
            yield 'new',k,j,r,read(ARCH/(name(src,j,r)+'.csv'))
def evaluate(stream):
    rows=[];times=[];agg=[];summary=[]
    meta={k:(a,v,p) for k,a,v,p in config()}
    for batch,k,j,r,g in stream:
        axis,v,p=meta[k]
        pick=choose(g,p)
        goal=bag(ref('57'),axis=axis,value=v)[0];T=goal['t_tr']*1.e6;L=goal['lambda_D']
        info=dict(batch=batch,key=k,axis=axis,value=v,seed=j,res=r,ref=T,refL=L)
        t=arr(g,'t');mass=np.max(abs(arr(g,'mean')-p.phi0))
        F=arr(g,'F');d=arr(g,'diss');sd=arr(g,'sd')
        b=dict(**info,peakvote=pick['vote']/p.M,minT=pick['first']/p.M,maxT=pick['last']/p.M,
               H=pick['H']/p.M,G=pick['G']/p.M,Q=pick['Q']/p.M,covered=int(pick['first']<=p.M*T<=pick['last']),
               relwidth=(pick['last']-pick['first'])/pick['vote']*100,
               mass=mass,rise=np.diff(F).max(),balance=100*(np.trapz(d,t*1.e-6)/(F[0]-F[-1])-1),
               Jbalance=100*(np.trapz(arr(g,'J'),t*1.e-6)/(.5*(sd[-1]**2-sd[0]**2))-1) if 'J'in g[0] else np.nan)
        times.append(b)
        for lab,w in pick.items():
            length=np.interp(w,t,arr(g,'ld')) if np.isfinite(w) else np.nan
            rows.append(dict(**info,method=lab,T=w/p.M,L=length,err=mape(w/p.M,T),errL=mape(length,L)))
    for batch in dict.fromkeys(arr(rows,'batch')):
        sub=bag(rows,batch=batch)
        for lab in dict.fromkeys(arr(sub,'method')):
            bymethod=bag(sub,method=lab);each=[]
            for k in CASES:
                h=bag(bymethod,key=k)
                if not h:continue
                v=mean(h,'T');w=mean(h,'L');z=h[0]
                each.append(dict(batch=batch,method=lab,key=k,axis=z['axis'],value=z['value'],n=len(h),ref=z['ref'],refL=z['refL'],
                    T=v,L=w,sd=np.std(arr(h,'T'),ddof=1),err=mape(v,z['ref']),errL=mape(w,z['refL'])))
            agg+=each
            vals=arr(each,'err');v=vals[np.isfinite(vals)];l=arr(each,'errL')
            reduced=[x for x in each if x['axis']!='M' and np.isfinite(x['err'])]
            if len(v)==0:continue
            d=dict(batch=batch,method=lab,n=len(v),err=v.mean(),median=np.median(v),worst=v.max(),below10=sum(v<=10),
                nL=sum(np.isfinite(l)),errL=np.nanmean(l) if np.any(np.isfinite(l)) else np.nan,noM=mean(reduced,'err'))
            summary.append(d)
            print(batch,lab,len(v),*[round(d[q],3) for q in ['err','median','worst','errL']])
    return rows,times,agg,summary
def run(old=False):
    from itertools import chain
    inp=old_cases() if old else chain(old_cases(),new_cases())
    values=evaluate(inp)
    for lab,g in zip(['predictions','events','conditions','scores'],values):put(lab,g)
    for k in ('previous','new'):
        g=bag(values[1],batch=k)
        if g:print(k,'coverage',sum(arr(g,'covered')),len(g),'width',np.median(arr(g,'relwidth')),'balance',max(abs(arr(g,'balance'))))
if __name__=='__main__':run('old'in sys.argv)
