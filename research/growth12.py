"""Statistical utilities retained from the growth study."""
from fields11 import ROOT,read,save,CASES,config,BASE,np
REF=ROOT/'reference'
def ref(k):return read(REF/(k+'.csv'))
def arr(g,k):return np.array([x[k] for x in g])
def mean(g,k):return np.mean(arr(g,k))
def bag(g,**q):return [r for r in g if all(r[k]==v for k,v in q.items())]
def mape(x,y):return 100*np.mean(abs(np.array(x)/y-1))
