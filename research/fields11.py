"""New CH solutions. Inputs are the parameter grid only. No target times used."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import replace
from pathlib import Path
import time,sys,os,csv
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
from field27 import BASE,GRID
import solver11 as solver
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'series11'
TAB=ROOT/'tables11'
RAW=ROOT/'cache11'
SEEDS=(112,113,114)
def config():
    for ax,vals in GRID.items():
        for v in vals:
            if ax!='phi0' and v==getattr(BASE,ax):continue
            yield ax+str(v),ax,v,replace(BASE,**{ax:v})
CASES={k:p for k,a,v,p in config()}
SPECIAL=('phi00.4','phi00.5','chi6.3','chi2.6','mp1.95')
def jobs():
    for j in SEEDS:
        for k in list(SPECIAL)+[k for k,a,v,p in config() if k not in SPECIAL and a!='M']:
            yield k,j,4
def audit():
    for k in SPECIAL:yield k,112,16
def name(k,j,r):return f'{k}_s{j}_r{r}'
def save(dest,rows):
    dest.parent.mkdir(exist_ok=True)
    with dest.open('w',newline='',encoding='utf-8-sig') as fp:
        w=csv.DictWriter(fp,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def read(dest):
    def asnum(x):
        try:return float(x)
        except ValueError:return x
    with dest.open(encoding='utf-8-sig') as fp:return [{k:asnum(x) for k,x in row.items()} for row in csv.DictReader(fp)]
def generate(job):
    k,j,r=job;f=RAW/(name(*job)+'.npz')
    if f.exists():return 'already present '+f.name
    ts=time.monotonic();p=CASES[k]
    assert p.M==1
    tau=p.linear_theory()[0]
    tt=np.rint(tau*1e9*np.arange(5,73)*.2).astype(int)
    solver.TIMES=tuple(tt)
    z=solver.integrate(p,j,n=256,res=r,end=tt[-1]*1e-9,keep=True)
    u=np.stack([z['u%d'%t] for t in tt])
    assert max(abs(u.mean((1,2),dtype=float)-p.phi0))<3e-7 and u.min()>0 and u.max()<1
    temp=f.with_suffix('.partial.npz')
    np.savez(temp,t=tt*1e-9,u=u,steps=z['series'][-1,11],reject=z['series'][-1,12],tau=tau)
    temp.replace(f)
    return '%s %d steps %.2fs'%(f.name,z['series'][-1,11],time.monotonic()-ts)
def batch(seq,fn,n=3):
    with ProcessPoolExecutor(n) as pool:
        fs={pool.submit(fn,t):t for t in seq}
        fails=[]
        for q in as_completed(fs):
            try:print(q.result(),flush=True)
            except Exception as e:
                import traceback
                traceback.print_exc();fails.append(fs[q])
        if fails:raise RuntimeError(fails)
if __name__=='__main__':
    RAW.mkdir(exist_ok=True)
    batch(list(jobs())+list(audit()),generate)
