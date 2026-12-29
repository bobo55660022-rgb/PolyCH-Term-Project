"""Measure wrapping and signed bridge/loop changes on independently simulated histories."""
from criterion13 import *
from network13 import network,transitions
from implicit13 import TMP,title,jobs13,initial
from turn12 import turns
TRACK=ROOT/'track13';IM=ROOT/'implicit13';PICT=ROOT/'frames13'
EXTRA=('phi00.26','phi00.28','phi00.32','phi00.45','chi5.0')
def context():
    return [job for job in holdout() if job[0] in TARGET+EXTRA]
def history13():
    return [(k,j,16) for k in TARGET for j in SEEDS]
def curve(z,p):
    # Compare to the exact linearized backward Euler amplification factor
    # at matched discrete times (not to a different time interpolation).
    n=256
    k,zeta=quad(n);amp=initial(p,112);h=rfft2(amp-p.phi0);h[0,0]=0.
    rate=p.M*k*(2*(p.chi-p.spinodal)-p.kappa*k)
    return k,zeta,h,rate
def process(job,implicit=False):
    tic=time.monotonic()
    key,j,r=job;p=CASES[key];cut=p.phi0+.01
    tag=title(*job) if implicit else name(*job);dst=TRACK/(tag+'.csv')
    if dst.is_file() and (not implicit or (IM/(tag+'.csv')).is_file()):return 'cached '+tag
    src=TMP/(tag+'.npz') if implicit else RAW13/(tag+'.npz')
    if not implicit and j in SEEDS and not src.exists():
        fields11.RAW=RAW13
        fields11.generate(job)
    if not src.exists():return 'missing '+tag
    with np.load(src) as data:
        z=data['u']
        if implicit:stats=data['stats']
        else:base=read((DATA if j in SEEDS else ARCH)/(tag+'.csv'))
    if implicit:
        base=[];k2,w,h,rate=curve(z,p)
        loggain=-np.log1p(-r*1.e-9*rate)
    snaps=[];track=[];previous=None
    # Track at the paper threshold, and for comparison at the mean.
    for i,f in enumerate(z):
        u=f.astype(float)
        if implicit:
            it,t,tau,nf,hard,maxit,res,err,drift,chi,P,D,lo,hi,sd=stats[i]
            d=diagnostic(u,p,t*1.e6)
            x=rfft2(u-p.phi0);x[0,0]=0
            v=h*np.exp(it*loggain)
            s=np.sqrt(np.sum(w*abs(v)**2))
            dist=np.sqrt(np.sum(w*abs(x-v)**2))/s
            d.update(step=it,iterations=nf,stiff=hard,maxit=maxit,preconditioned=res,unscaled=err,mass64=drift,
                  chi64=chi,P64=P,sd64=sd,sdLinear=s,linearDiff=dist)
            base.append(d)
        row=base[i]
        q=network(u,cut,row['b0'],row['b1'])
        alt=network(u,p.phi0)
        # Exact consistency at the chosen mask. Piecewise-linear trajectories
        # between endpoints can miss two flips of the same pixel.
        if previous is None:
            ev={k:0 for k in transitions(u,u,cut)}
        else:
            ev=transitions(previous,u,cut)
            assert row['b0']-base[i-1]['b0']==ev['db0']
            assert row['b1']-base[i-1]['b1']==ev['db1']
        previous=u
        if (not implicit or i%4==0) and np.min(abs(u-cut))>0:
            net,mag,edg,ell=turns(u-cut)
            assert np.isclose(net,row['chi']) and edg==row['P']
        else:net=mag=ell=np.nan
        track.append(dict(key=key,seed=j,tag=tag,i=i,t=row['t'],tau=row['t']*1.e-6/p.linear_theory()[0],
               P=row['P'],chi=row['chi'],net=net,mag=mag,length=ell,
               meanBoth=alt['both'],meanR=alt['richRank'],meanP=alt['poorRank'],**q,**ev))
    picks=choose(base,p);t=arr(base,'t')
    if not implicit and key in TARGET and j==181 or implicit and r in (4,64):
        idx=sorted(set(int(np.argmin(abs(t-picks[lab]))) for lab in ('chi','P','vote','gradMax') if np.isfinite(picks[lab])))
        xx=PICT/(tag+'.npz')
        np.savez_compressed(xx,idx=idx,u=z[idx])
    if implicit:save(IM/(tag+'.csv'),base)
    save(dst,track)
    return tag+' done in %.2f s'%(time.monotonic()-tic)
def run(missing_ok=False,only=None):
    for d in (TRACK,IM,PICT):d.mkdir(exist_ok=True)
    for imp,seq in [(False,context()+history13()),(True,jobs13())]:
        if only is not None and only!=int(imp):continue
        for job in seq:
            s=process(job,imp)
            if not missing_ok and s.startswith('missing'):raise FileNotFoundError(s)
            print(s,flush=True)
if __name__=='__main__':
    run('partial'in sys.argv,0 if 'new'in sys.argv else 1 if 'fixed'in sys.argv else None)
