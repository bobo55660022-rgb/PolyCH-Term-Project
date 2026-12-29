"""Assess candidate end times with no per-target switching or fitted time scales."""
from evidence13 import *
def evaluate_phases():
    raw=[];rows=[];scores=[]
    for k,ax,v,p in config():
        key=k if ax!='M' else 'phi00.4'
        t0,l0=targets(k)
        for j in NEW:
            tag=name(key,j,16 if key in FINE else 4)
            b=read(ARCH/(tag+'.csv'));q=read(AREA/(tag+'.csv'))
            t=arr(b,'t');power=arr(b,'diss');rho=arr(q,'fraction')
            start=choose(b,p);co=candidates(q,b,p)
            # First descent through half the maximum after the power peak.
            down=hit(t,.5-power/power.max(),t>=start['Q'])
            z=dict(before=co['edgeRate'],power=start['Q'],powerHalf=down,
                   coarea=co['peak'],gradient=start['gradMax'],eq=start['eq'])
            for u in (.5,.8,.9,.95,.99):
                z['frac'+str(round(100*u))]=hit(t,rho-u)
            for lab,w in z.items():
                raw.append(dict(key=k,seed=j,lab=lab,t=w/p.M,L=np.interp(w,t,arr(b,'ld')),ref=t0,refL=l0,
                    err=mape(w/p.M,t0),opp=np.interp(w,t,-arr(b,'Jnl')/np.where(arr(b,'Jlin')>0,arr(b,'Jlin'),np.nan))))
        for lab in z:
            g=bag(raw,key=k,lab=lab)
            a=mean(g,'t');l=mean(g,'L')
            rows.append(dict(key=k,lab=lab,hard=int(k in ('phi00.5','chi6.3','chi2.6')),t=a,L=l,ref=t0,refL=l0,
                   err=mape(a,t0),errL=mape(l,l0)))
    for lab in z:
        for group in ('all','outliers','rest'):
            v=[d for d in bag(rows,lab=lab) if group=='all' or (group=='outliers')==bool(d['hard'])]
            f=[d for d in v if np.isfinite(d['t'])]
            a=lambda s:mean(f,s) if f else np.nan
            scores.append(dict(method=lab,group=group,n=len(f),total=len(v),err=a('err'),errL=a('errL')))
        print(lab,[(g['n'],round(g['err'],2)) for g in scores[-3:]])
    put('stage_seed',raw);put('stage_conditions',rows);put('stage_scores',scores)
def weighted_checks():
    # Candidate times differ only by their prescribed event. No target-dependent switching.
    h=tab('weighted_condition');g=tab('weighted_seed')
    out=[];plate=[];batch=[]
    for sample in ['new','prior','pooled']:
        for k,ax,v,p in config():
            t0,_=targets(k)
            d=dict(batch=sample,key=k,axis=ax,value=v,ref=t0)
            for l in ['P','Q','Cw','Hw','wmedian','joint']:
                z=bag(h,batch=sample,key=k,method=l)[0]
                d[l]=z['T'];d[l+'e']=z['err']
            d['change']=d['wmediane']-d['Pe'];out.append(d)
        q=bag(out,batch=sample)
        for group in ('all','noM','phi0','M','chi','kappa','mp'):
            a=[z for z in q if group=='all' or z['axis']==group or (group=='noM' and z['axis']!='M')]
            batch.append(dict(batch=sample,group=group,n=len(a),
                **{lab:mean(a,lab+'e') for lab in ['P','Q','Cw','Hw','wmedian','joint']},
                wins=int(sum(arr(a,'change')<0)),ties=int(sum(arr(a,'change')==0))))
    for d in bag(g,batch='pooled',method='wmedian'):
        v={z['method']:z['T'] for z in bag(g,batch='pooled',key=d['key'],seed=d['seed'])}
        plate.append(dict(key=d['key'],seed=d['seed'],vote=v['wmedian'],**{l:int(v['wmedian']==v[l]) for l in ('Cw','Hw','Q')},
                width=100*np.ptp([v['Cw'],v['Hw'],v['Q']])/v['wmedian']))
    put('transfer',out);put('byaxis',batch);put('coincide',plate)
    print('weighted coincidences',[int(total(plate,k)) for k in ['Cw','Hw','Q']])
def check_frequency():
    samples=[];summ=[]
    for key,j,r in jobs13():
        tag=title(key,j,r)
        g=read(IM/(tag+'.csv'));T,L=targets(key)
        t=arr(g,'t')
        # Uniform clock independent of tau. Keep only samples within the measured interval.
        for period in (2,4,10,20,40):
            for m in range(20):
                phase=period*m/20
                s=np.arange(phase,max(t)+1.e-9,period)
                s=s[(s>=min(t))&(s<=max(t))]
                for field in ['P64','chi64','diss']:
                    method='chi' if field=='chi64' else 'P' if field=='P64' else 'Q'
                    y=np.interp(s,t,arr(g,field))
                    tm=peak(s,y) if len(s)>2 else np.nan
                    samples.append(dict(key=key,tag=tag,period=period,phase=phase,method=method,nt=len(s),time=tm,ref=T))
            for method in ('P','chi','Q'):
                a=bag(samples,tag=tag,period=period,method=method)
                values=arr(a,'time');v=values[np.isfinite(values)]
                vals=[min(v),np.median(v),max(v),mape(v,T)] if len(v) else [np.nan]*4
                summ.append(dict(key=key,tag=tag,method=method,period=period,ref=T,n=len(v),
                     lo=vals[0],mid=vals[1],hi=vals[2],err=vals[3],
                     spacing=min(np.diff(t)),interp=int(period<max(np.diff(t)))))
    put('clock_phase',samples);put('clock_summary',summ)
if __name__=='__main__':
    evaluate_phases()
    if 'partial' not in sys.argv:weighted_checks();check_frequency()
