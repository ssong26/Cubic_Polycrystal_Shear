"""Short search with four levels, started just below the best three-level gap 4.63e-5 (a=1e6, y=1.5, x=1).
Prints the start value if nothing better is found. About one minute on four cores."""
import warnings, time; warnings.filterwarnings('ignore')
from multiprocessing import get_context
from cubic_min_shear import search
from finite_bound import t0,smax
y=1.5; V=(2+3*y)/10; R=2.5/(2+3/y); lo=t0(smax(y),y)/2; START=4.62e-5
def f(seed):
    mu=search(4,1e6,1,y,lo+START*(V-R),10,seed); return (mu-lo)/(V-R)
if __name__=='__main__':
    with get_context('spawn').Pool(4) as p: g=p.map(f,range(400,412),chunksize=1)
    print('levels 4, start %.3e, best %.3e, runs that improved: %d of %d'%(START,min(g),sum(x<START*(1-1e-6) for x in g),len(g)))
