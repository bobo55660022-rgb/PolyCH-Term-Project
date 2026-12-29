"""Post hoc comparisons only. Reference times are used only for scoring and diagnostics."""
from track13 import *
from interface13 import AREA,candidates
def targets(k):
    a,v=next((ax,v) for key,ax,v,p in config() if key==k)
    x=bag(ref('57'),axis=a,value=v)[0]
    return x['t_tr']*1e6,x['lambda_D']
def total(g,lab):return sum(arr(g,lab))
def analyze_network():
    single=[];bykey=[];frame=[];budgetRows=[]
    methods=['birth','death','merge','split','open','fill','sneg','spos','saddles','changes','ties']
    for k,j,r in context()+history13():
        tag=name(k,j,r);g=read(TRACK/(tag+'.csv'))
        u=read((DATA if j in SEEDS else ARCH)/(tag+'.csv'));t=arr(g,'t')
        assert len(g)==68 and np.array_equal(t,arr(u,'t'))
        assert np.all(arr(g,'components')-arr(g,'cycles')==arr(u,'chi4'))
        assert np.all(arr(g,'dualChi')==arr(u,'chi4'))
        assert np.all(np.diff(arr(g,'components'))==arr(g,'db0')[1:])
        assert np.all(np.diff(arr(g,'cycles'))==arr(g,'db1')[1:])
        T,L=targets(k);a=choose(u,CASES[k]);i=np.argmin(abs(t-T))
        late=[q for q in g if q['tau']>=8-1.e-3]
        q=g[i]
        single.append(dict(key=k,seed=j,ref=T,near=q['t'],at=q['both'],chi=q['chi'],chi4=q['components']-q['cycles'],
           beta0=q['components'],beta1=q['cycles'],rank=q['richRank'],poor=q['poorRank'],frames=len(late),
           **{f:total(late,f) for f in ['both','both4','both8','meanBoth']},
           min0=min(arr(late,'components')),min1=min(arr(late,'cycles')),zero=sum(arr(late,'chi')<=0)))
        for d in g:
            frame.append(dict(key=k,seed=j,i=d['i'],t=d['t'],tau=d['tau'],rich=d['richRank'],poor=d['poorRank'],
                both=d['both'],chi=d['chi'],beta0=d['components'],beta1=d['cycles'],merge=d['merge'],split=d['split'],
                hole=d['open'],fill=d['fill'],Q=a['Q'],P=a['P']))
        for window,sub in [('whole',g),('toQ',[d for d in g if d['t']<=a['Q']]),('afterQ',[d for d in g if d['t']>a['Q']])]:
            v={f:total(sub,f) for f in methods}
            budgetRows.append(dict(key=k,seed=j,window=window,**v,db0=total(sub,'db0'),db1=total(sub,'db1')))
    for key in dict.fromkeys(arr(single,'key')):
        g=bag(single,key=key);h=bag(budgetRows,key=key,window='whole');f=total(g,'frames')
        d=dict(key=key,n=len(g),at=total(g,'at'),frames=f,**{l:total(g,l) for l in ['both','both4','both8','meanBoth','zero']},
            **{l:mean(g,l) for l in ('beta0','beta1','chi4')},**{l:mean(h,l) for l in methods})
        bykey.append(d)
        print(key,len(g),*[round(d[q],2) for q in ('frames','both','both4','both8','meanBoth','at','beta0','beta1','merge','split','open','fill','ties')])
    put('network_seed',single);put('network_summary',bykey);put('network_frames',frame);put('bridges',budgetRows)
def nonlinearity():
    out=[];med=[]
    for k,ax,v,p in config():
        src='phi00.4' if ax=='M' else k;T,L=targets(k)
        for j in NEW:
            tag=name(src,j,16 if src in FINE else 4)
            g=read(ARCH/(tag+'.csv'));y=read(AREA/(tag+'.csv'));t=arr(g,'t')
            x=choose(g,p);f=candidates(y,g,p)
            lin=arr(g,'Jlin');nl=arr(g,'Jnl')
            for lab,tm in [('target',T*p.M),('vote',x['vote']),('growth',f['edgeRate']),('P',x['P']),('late',f['peak'])]:
                def val(source,key):return np.interp(tm,t,arr(source,key))
                den=np.interp(tm,t,lin)
                out.append(dict(key=k,axis=ax,value=v,seed=j,stage=lab,t=tm/p.M,ref=T,err=mape(tm/p.M,T),fraction=val(y,'fraction'),
                     defect=val(y,'defect'),spin=val(g,'spin'),sd=val(g,'sd'),diss=val(g,'diss')/max(arr(g,'diss')),
                     G=val(g,'Fgrad')/max(arr(g,'Fgrad')),P=val(g,'P')/max(arr(g,'P')),H=val(g,'massPair')/max(arr(g,'massPair')),
                     Jlin=den*p.M,Jnl=np.interp(tm,t,nl)*p.M,opposition=-np.interp(tm,t,nl)/den if den>0 else np.nan,
                     cap=val(y,'coarea')/max(arr(y,'coarea'))))
        for stage in ('target','vote','growth','P','late'):
            g=bag(out,key=k,stage=stage)
            med.append(dict(key=k,stage=stage,**{l:mean(g,l) for l in ('t','ref','err','fraction','spin','sd','diss','G','P','H','opposition','cap')}))
    put('physics_seed',out);put('physics',med)
    for m in sorted(bag(med,stage='target'),key=lambda x:-x['fraction'])[:6]:
        print(m['key'],*[round(m[l],4) for l in ('fraction','diss','P','opposition','cap')])
def fixed(partial=False):
    detail=[];cadence=[];fine=[];sample=[];cmp=[]
    for job in jobs13():
        key,j,r=job;tag=title(*job);fn=IM/(tag+'.csv')
        if partial and (not fn.exists() or not (AREA/(tag+'.csv')).exists()):continue
        u=read(fn);g=read(TRACK/(tag+'.csv'));v=read(AREA/(tag+'.csv'))
        t=arr(u,'t');p=CASES[key];T,L=targets(key);tau=p.linear_theory()[0]*1.e6
        meta=dict(key=key,seed=j,step=r,tag=tag,ref=T,refL=L)
        s=choose(u,p);z=candidates(v,u,p);b=u[-1]
        d=np.trapz(arr(u,'diss'),t*1e-6)/(u[0]['F']-b['F'])-1
        rise=np.max(np.diff(arr(u,'F')))
        row=dict(**meta,steps=b['step'],iterations=b['iterations'],hard=b['stiff'],maxit=b['maxit'],
             mass=b['mass64'],res=b['preconditioned'],raw=b['unscaled'],rise=rise,balance=d*100,low=min(arr(u,'low')),high=max(arr(u,'high')),
             diffmask=sum(arr(u,'chi')!=arr(u,'chi64')),diffP=sum(arr(u,'P')!=arr(u,'P64')),
             linear5=hit(t,arr(u,'linearDiff')-.05),linear10=hit(t,arr(u,'linearDiff')-.10),edge=z['edgeRate'],
             fracRef=np.interp(T,t,arr(v,'fraction')),fracVote=np.interp(s['vote'],t,arr(v,'fraction')),
             areaMax=z['peak'],P64=peak(t,arr(u,'P64')),E64=peak(t,arr(u,'chi64')),**s)
        detail.append(row)
        print('implicit',tag,*[round(row[l],4) for l in ('chi','P','H','Q','G','edge','eq','half','linear10','fracRef','balance')])
        assert np.all(arr(g,'components')-arr(g,'cycles')==arr(u,'chi4'))
        assert np.all(np.diff(arr(g,'cycles'))==arr(g,'db1')[1:])
        assert np.all(np.diff(arr(g,'components'))==arr(g,'db0')[1:])
        for factor in [1,2,4,8,16,32]:
            for offset in range(factor):
                a=u[offset::factor];a2=v[offset::factor]
                q=choose(a,p);y=candidates(a2,a,p)
                sample.append(dict(**meta,stepTau=factor*.05,offset=offset,chi=q['chi'],P=q['P'],H=q['H'],G=q['G'],Q=q['Q'],vote=q['vote'],edge=y['edgeRate']))
            for lab in ['chi','P','vote','edge']:
                w=arr(sample[-factor:],lab);w=w[np.isfinite(w)]
                vals=[w.min(),np.median(w),w.max(),mape(w,T),np.median(abs(w-row[lab]))] if len(w) else [np.nan]*5
                cadence.append(dict(**meta,stepTau=factor*.05,method=lab,valid=len(w),total=factor,lo=vals[0],mid=vals[1],hi=vals[2],
                  err=vals[3],shift=vals[4],encloses=int(vals[0]<=T<=vals[2])))
        # Compare aligned tau grids only. The initial realization is shared.
        y=read(DATA/(name(key,j,16)+'.csv'));q=choose(y,p)
        for l in ('P','chi','vote','Q','H','G','eq'):
            coarse=choose(u[::4],p)[l]
            cmp.append(dict(**meta,method=l,adaptive=q[l],aligned=coarse,dense=s[l],integrator=100*(q[l]/coarse-1),
                        sample=100*(coarse/s[l]-1),rel=100*(s[l]/T-1)))
        for sign in (0,1):
            for k in (1,4,16):
                sub=g[sign::k] if sign<k else []
                if not sub:continue
                fine.append(dict(**meta,skip=k,offset=sign,n=len(sub),both=total(sub,'both'),mean=total(sub,'meanBoth'),
                   negative=sum(arr(sub,'chi')<=0),ties=total(sub,'ties')))
    if detail:
        for l,g in [('fixed',detail),('cadence',cadence),('samples',sample),('integrator',cmp),('fixed_network',fine)]:put(l,g)
if __name__=='__main__':
    analyze_network();nonlinearity();fixed('partial'in sys.argv)
