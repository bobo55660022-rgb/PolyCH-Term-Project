"""Identify information lost when a boundary count is used for integrated curvature."""
from criterion13 import *
from network13 import network
from turn12 import turns
def geometry(u,cut):
    mask=u>=cut;n=len(u)
    e4,e8,e,P,d,v=grid(u,cut)
    E,absE,edges,length=turns(u-cut)
    assert abs(E-e)<1.e-7 and edges==P
    _,_,_,C=measure_geometry(mask)
    px=np.sum(mask!=np.roll(mask,1,1));py=P-px
    opened=np.sum(mask[1:]!=mask[:-1])+np.sum(mask[:,1:]!=mask[:,:-1])
    q=network(u,cut)
    avg=(u+np.roll(u,-1,0)+np.roll(u,-1,1)+np.roll(np.roll(u,-1,0),-1,1))/4
    _,_,ec,A,_,_=grid(avg,cut)
    net=network(avg,cut)
    pi=np.pi
    return dict(e4=e4,e8=e8,turn=e,absTurn=absE,dual=q['dualChi'],fore=net['dualChi'],chifour=ec,
          M1=C/(2*pi),M2=e/pi,projx=px/(2*pi),projy=py/(2*pi),axis=P/(4*pi),crofton=C/pi**2,
          contour=length*n/pi**2,unwrapped=opened/(4*pi),avgP=A/(4*pi),px=px,py=py,P=P,length=length,C=C/n)
def run():
    out=[];cases=[];x=ref('3a')
    with np.load(ROOT/'reference/digitized_fields.npz') as z:
        for tag in z.files:
            fig,phi,t=tag.split('_')
            if t=='0':continue
            tau=int(t)*1.e-6;u=z[tag].astype(float)
            goal=np.interp(tau,arr(x,'t'),arr(x,'chi')) if fig=='f2' else np.nan
            for d in (.005,.01,.015):
                out.append(dict(tag=tag,fig=fig,t=tau*1.e6,phi=float(phi),delta=d,ref=goal,**geometry(u,float(phi)+d)))
    for n in (128,256,512):
        a=(np.arange(n)+.237)/n-.5;x,y=np.meshgrid(a,a)
        for name,u in [('square',.20-np.maximum(abs(x),abs(y))),
            ('diamond',.20*np.sqrt(2)-(abs(x)+abs(y))),
            ('disk',.20-np.hypot(x,y)),('two',.10-np.hypot(abs(x)-.20,y)),
            ('ring',np.minimum(.20-np.hypot(x,y),np.hypot(x,y)-.10)),
            ('band',.1-abs(x))]:
            z=geometry(u,0.)
            cases.append(dict(shape=name,n=n,**z))
    q=bag(out,fig='f2',delta=.01);s=[]
    for m in ('turn','e4','e8','absTurn','dual','fore','chifour','M1','M2','projx','projy','axis','crofton','contour','unwrapped','avgP'):
        e=100*abs(arr(q,m)/arr(q,'ref')-1)
        s.append(dict(method=m,err=e.mean(),maximum=e.max(),**{'t%d'%round(r['t']):r[m] for r in q}))
    put('geometry',out);put('rotation',cases);put('inverse',s)
    for r in s:print(r['method'],round(r['err'],3),round(r['maximum'],3))
    for r in bag(cases,n=256):print(r['shape'],*[round(r[k],3) for k in ('length','turn','P','axis','crofton','contour')])
if __name__=='__main__':run()
