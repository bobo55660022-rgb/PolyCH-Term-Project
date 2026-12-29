"""Independent periodic polygonal turning angles for a scalar threshold level set."""
from growth12 import *
from topo11 import grid
from numba import njit
@njit(cache=True)
def turns(f):
    n=len(f);entries=np.zeros(2*n*n,np.complex128);exits=np.zeros_like(entries)
    total=0.;xy=(0j,1.+0j,1.+1j,1j);pt=np.zeros(4,np.complex128);idx=np.zeros(4,np.int64)
    for y in range(n):
        b=(y+1)%n
        for x in range(n):
            a=(x+1)%n
            v=(f[y,x],f[y,a],f[b,a],f[b,x])
            ids=(y*n+x,n*n+y*n+a,b*n+x,n*n+y*n+x)
            m=0
            for e in range(4):
                h=(e+1)%4
                if (v[e]>0)==(v[h]>0):continue
                idx[m]=e;m+=1
                pt[e]=xy[e]+v[e]/(v[e]-v[h])*(xy[h]-xy[e])
            if m==0:continue
            if m==4 and v[0]*v[2]<v[1]*v[3]:
                idx[1],idx[3]=3,1
            for j in range(0,m,2):
                s=idx[j];t=idx[j+1]
                if v[s]<0:s,t=t,s
                z=pt[t]-pt[s]
                assert abs(z)>0 and exits[ids[s]]==0 and entries[ids[t]]==0
                entries[ids[t]]=z;exits[ids[s]]=z;total+=abs(z)
    net=0.;gross=0.;P=0
    for k in range(len(entries)):
        assert (entries[k]==0)==(exits[k]==0)
        if entries[k]!=0:
            angle=np.angle(exits[k]*np.conj(entries[k]))
            net+=angle;gross+=abs(angle);P+=1
    return net/(2*np.pi),gross/(2*np.pi),P,total/n
