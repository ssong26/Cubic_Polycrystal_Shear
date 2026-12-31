"""Gap between laminate constructions with 1, 2, 3 levels and the limit bound of Theorem 1.1(c), a=1e6, y=1.5 (x=1),
as a fraction of the Voigt-Reuss interval. About one minute on four cores."""
import warnings; warnings.filterwarnings('ignore')
from multiprocessing import get_context
from cubic_min_shear import search
from finite_bound import t0,smax
y=1.5; V=(2+3*y)/10; R=2.5/(2+3/y); lo=t0(smax(y),y)/2
def f(p):
    d,seed,n,start=p; return d,(search(d,1e6,1,y,lo+start*(V-R),n,seed)-lo)/(V-R)
if __name__=='__main__':
    P=[(1,s,20,.5) for s in (1,2)]+[(2,s,25,2e-3) for s in (1,2,3,4)]+[(3,s,30,2e-4) for s in (12,15,20,60,63,67,69,71)]
    with get_context('spawn').Pool(4) as p: out=p.map(f,P,chunksize=1)
    for d in (1,2,3): print('levels',d,'gaps',' '.join('%.2e'%g for g in sorted(g for e,g in out if e==d)))
