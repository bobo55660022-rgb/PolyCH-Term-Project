"""Chemical-potential projection on identical fields, no dynamics inferred from a truncated polynomial."""
from evidence13 import *
CHEM=ROOT/'chem13'
def work(u,p):
    k2,w=quad(len(u));h=rfft2(u);lap=irfft2(-k2*h)
    x=p.phi0;v=u-x
    def J(a):return p.M*np.mean(lap*a)
    N=p.df(u)-p.df(x)
    g=-p.kappa*lap
    value=J(N+g)
    jp=J(-2*(p.chi-p.spinodal)*v+g)
    row=dict(J=value,J1=jp,outside=np.mean(abs(v)>=min(x,1-x)),sd=u.std())
    term=v.copy();total=jp
    for m in range(2,6):
        term*=v
        coeff=(((-1)**(m+1))/(p.mp*x**m)+1/(p.ms*(1-x)**m))/m
        total+=coeff*J(term)
        row['J'+str(m)]=total
    return row
def derive(job):
    k,j,r=job;tag=title(*job);dest=CHEM/(tag+'.csv')
    if dest.exists():return
    with np.load(TMP/(tag+'.npz')) as z:
        raw=[dict(t=t*1e6,**work(u.astype(float),CASES[k])) for u,t in zip(z['u'],z['stats'][:,1])]
    save(dest,raw)
def run(partial=False):
    rows=[];cross=[]
    for job in jobs13():
        k,j,r=job;tag=title(*job);f=IM/(tag+'.csv')
        if not f.is_file() and partial:continue
        b=read(f)
        if not (CHEM/(tag+'.csv')).is_file():derive(job)
        g=read(CHEM/(tag+'.csv'));t=arr(g,'t')
        J=arr(g,'J');peakJ=max(J)
        assert np.allclose(J,arr(b,'J'),atol=1e-7) and np.allclose(arr(g,'J1'),arr(b,'Jlin'),atol=1e-7)
        s=choose(b,CASES[k]);T,L=targets(k)
        for label,start,end in [('early',t[0],s['chi']),('build',s['chi'],s['Q']),('after',s['Q'],t[-1])]:
            ok=(t>=start)&(t<=end)
            z=dict(tag=tag,key=k,step=r,window=label,left=start,right=end,n=sum(ok),
                      far=100*max(arr(g,'outside')[ok]),delta=100*max(arr(b,'linearDiff')[ok]))
            for order in range(1,6):
                pred=arr(g,'J'+str(order))
                z['err'+str(order)]=100*np.sum(abs(pred[ok]-J[ok]))/np.sum(abs(J[ok]))
            rows.append(z)
        for event,tm in [('E',s['chi']),('Q',s['Q']),('P',s['P']),('paper',T)]:
            d=dict(key=k,tag=tag,step=r,event=event,time=tm,ref=T,relative=np.interp(tm,t,J)/peakJ,
             diff=np.interp(tm,t,arr(b,'linearDiff')),far=np.interp(tm,t,arr(g,'outside')))
            for q in ['J','J1','J2','J3','J4','J5']:d[q]=np.interp(tm,t,arr(g,q))
            cross.append(d)
    if rows:
        put('chem_ratio',rows);put('chem_times',cross)
        for d in rows:print(d['tag'],d['window'],*[round(d[k],3) for k in ('err1','err3','err5','far')])
if __name__=='__main__':
    CHEM.mkdir(exist_ok=True)
    run('partial'in sys.argv)
