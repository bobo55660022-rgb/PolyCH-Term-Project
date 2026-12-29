"""Periodic superlevel complexes. A wrapping test lifts graph paths to Z^2.
For saddle classification only, a 4-connected search checks the other side
of a prospective bridge, so loop and component events are not conflated.
"""
from diagnose13 import np,njit,grid,budget
@njit(cache=True)
def wrap(mask,diagonal=False):
    n=len(mask);N=n*n
    X=np.zeros(N,np.int32);Y=np.zeros(N,np.int32);used=np.zeros(N,np.uint8)
    queue=np.empty(N,np.int32);hit=mask.ravel()
    dx=(1,0,-1,0,1,1,-1,-1);dy=(0,1,0,-1,1,-1,1,-1)
    comp=loops=rank=largest=finite=0;firstx=firsty=0
    for start in range(N):
        if used[start] or not hit[start]:continue
        comp+=1;tail=1;head=0;queue[0]=start;used[start]=1;iswrap=False
        while head<tail:
            a=queue[head];head+=1
            x=a%n;y=a//n
            for d in range(8 if diagonal else 4):
                r=(x+dx[d])%n+((y+dy[d])%n)*n
                if not hit[r]:continue
                u=X[a]+dx[d];v=Y[a]+dy[d]
                if not used[r]:
                    X[r]=u;Y[r]=v;queue[tail]=r;tail+=1;used[r]=1
                else:
                    ux=u-X[r];uy=v-Y[r]
                    if ux or uy:
                        assert ux%n==0 and uy%n==0
                        iswrap=True
                        if rank==0:rank=1;firstx=ux;firsty=uy
                        elif rank==1 and ux*firsty-uy*firstx!=0:rank=2
        if iswrap:loops+=1
        else:finite+=1
        largest=max(largest,tail)
    return comp,rank,loops,largest,finite
def network(u,cut,fg=None,bg=None):
    m=u>=cut
    c,r,n,l,f=wrap(m,False)
    b,s,j,v,a=wrap(~m,True)
    _,r8,_,_,_=wrap(m,True)
    _,s4,_,_,_=wrap(~m,False)
    h4,h8,e,P,_,_=grid(u,cut)
    b1=c-h4+int(m.all())
    if m.any() and not m.all():
        assert b1==b-1+r and r+s==2
    if fg is not None:assert fg==c and bg==b1
    return dict(components=c,cycles=b1,richRank=r,poorRank=s,rich8=r8,poor4=s4,
        wraps=n,voidWrap=j,largest=l/m.size,largestP=v/m.size,finite=f,finiteP=a,
        dualChi=f-a,both=int(r>0 and s>0),both4=int(r>0 and s4>0),both8=int(r8>0 and s>0))
@njit(cache=True)
def neighbor_components(m,a,seen,queue,stamp,n):
    # m[a] is false. Count disconnected groups meeting the vertex.
    x=a%n;y=a//n
    near=((x+1)%n+y*n,(x-1)%n+y*n,x+((y+1)%n)*n,x+((y-1)%n)*n)
    count=0
    for v in near:
        if not m[v] or seen[v]==stamp:continue
        count+=1
        seen[v]=stamp;queue[0]=v;head=0;tail=1
        while head<tail:
            w=queue[head];head+=1;x1=w%n;y1=w//n
            for j in ((x1+1)%n+y1*n,(x1-1)%n+y1*n,x1+((y1+1)%n)*n,x1+((y1-1)%n)*n):
                if m[j] and seen[j]!=stamp:
                    seen[j]=stamp;queue[tail]=j;tail+=1
            if (head%32)==1:
                done=True
                for z in near:
                    if m[z] and seen[z]!=stamp:done=False
                if done:return count
    return count
@njit(cache=True)
def classify(before,after,level):
    n=len(before);N=n*n
    x=before.ravel();y=after.ravel();m=x>=level
    idx=np.flatnonzero(m!=(y>=level))
    fract=(level-x[idx])/(y[idx]-x[idx])
    seq=np.argsort(fract)
    seen=np.zeros(N,np.int32);queue=np.empty(N,np.int32)
    bi=di=split=merge=opening=filling=insert=remove=ties=0
    for j in range(len(idx)):
        a=idx[seq[j]]
        if j and fract[seq[j]]==fract[seq[j-1]]:ties+=1
        row=a//n;col=a%n;xp=(col+1)%n;xm=(col-1)%n;yp=(row+1)%n*n;ym=(row-1)%n*n
        l=m[row*n+xm];r=m[row*n+xp];up=m[ym+col];down=m[yp+col]
        e=int(l)+int(r)+int(up)+int(down)
        faces=int(up and l and m[ym+xm])+int(up and r and m[ym+xp])+int(down and l and m[yp+xm])+int(down and r and m[yp+xp])
        k=1-e+faces
        old=m[a];m[a]=False
        if e==0:
            if old:di+=1
            else:bi+=1
        elif faces==4:
            if old:opening+=1
            else:filling+=1
        elif k<0:
            neighbors=neighbor_components(m,a,seen,queue,j+1,n)
            q=neighbors-1;loops=-k-q
            assert q>=0 and loops>=0
            if old:split+=q;filling+=loops;remove-=k
            else:merge+=q;opening+=loops;insert-=k
        else:assert k==0
        m[a]=not old
    return bi,di,merge,split,opening,filling,insert,remove,ties,len(seq)
def transitions(u,v,cut):
    a=classify(u,v,cut)
    d=dict(zip(('birth','death','merge','split','open','fill','sneg','spos','ties','moves'),a))
    d['db0']=a[0]-a[1]-a[2]+a[3];d['db1']=a[4]-a[5]
    d['saddles']=a[6]+a[7]
    d['changes']=sum(a[:6])
    b=budget(u,v,cut)
    assert d['db0']-d['db1']==b['net']
    if not d['ties']:assert d['saddles']==b['positive_saddles']+b['negative_saddles']
    return d
def test():
    n=22;a=np.zeros((n,n))
    a[:,4:8]=1
    assert network(a,.5)['both']==1 and network(a,.5)['cycles']==1
    a[10,:]=1
    assert network(a,.5)['richRank']==2 and network(a,.5)['cycles']==2
    g=np.zeros_like(a);g[3:14,3:14]=1;g[6:11,6:11]=0
    assert network(g,.5)['cycles']==1 and network(g,.5)['richRank']==0
    b=np.zeros_like(a);b[5,3]=b[5,5]=1;c=b.copy();c[5,4]=1
    assert transitions(b,c,.5)['merge']==1
    assert transitions(c,b,.5)['split']==1
    ring=g.copy();ring[3:6,8]=0
    assert transitions(ring,g,.5)['open']==1
    assert transitions(g,ring,.5)['fill']==1
    rng=np.random.default_rng(731)
    for j in range(36):
        u=rng.random((18,18));v=rng.random((18,18));cut=rng.uniform(.2,.8)
        m=network(u,cut);q=network(v,cut);d=transitions(u,v,cut)
        assert (q['components']-m['components'],q['cycles']-m['cycles'])==(d['db0'],d['db1'])
        for a,b in [('merge','split'),('open','fill'),('birth','death')]:
            assert transitions(v,u,cut)[b]==d[a]
    print('Passed torus duality, ring vs wrap, 36 randomized event reversals.')
if __name__=='__main__':test()
