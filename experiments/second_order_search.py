"""Weak anisotropy: which laminates lose the most energy at second order?  Floating point, not part of the proofs.
A grain is H (degree 4, |H|^2=6/5).  A layer interface with jump D and normal n loses sum_M w_M |D_M|^2.
Reported: largest loss/(6/5) found, to be compared with w* = max(w0,w1,w2) (lower bound) and w2 (path of Section 5.3).
Needs numpy scipy jax.   Run: python3 second_order_search.py"""
import numpy as np, jax, jax.numpy as jnp
jax.config.update('jax_enable_x64',True)
from scipy.optimize import minimize
from math import comb
NRM=np.array([comb(8,k) for k in range(9)],float)
def wts(r): return np.array([4*(4*r+17)/35/(r+2),(7*r+26)/14/(r+2),(4*r+11)/7/(r+2),.5,0])
def rotm(q):
    q=q/jnp.linalg.norm(q);w,x,y,z=q
    return jnp.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
# a degree-4 harmonic is evaluated on null vectors e+2tn-t^2 conj(e); the coefficient of t^(4-M) has weight M about n
T=np.exp(2j*np.pi*np.arange(9)/9); DFT=jnp.array(np.array([[t**(-k) for t in T] for k in range(9)])/9); MM=np.abs(np.arange(9)-4); K=1.
def loss(F,q,w):
    Q=rotm(q); e=Q[:,0]+1j*Q[:,1]; n=Q[:,2]; W=e[None]+2*T[:,None]*n[None]-(T**2)[:,None]*e.conj()[None]
    c=DFT@jnp.einsum('ijkl,ti,tj,tk,tl->t',F,W,W,W,W); return K*jnp.sum((c.real**2+c.imag**2)/NRM*w[MM])
H0=sum(np.einsum('i,j,k,l->ijkl',*[np.eye(3)[a]]*4) for a in range(3)); K=1.2/float(loss(jnp.array(H0),jnp.array([1.,.3,.2,.5]),jnp.ones(5)))
def Hr(q): R=rotm(q); return jnp.einsum('ia,ja,ka,la->ijkl',R,R,R,R)
def make(d):
    m=2**d
    def f(p,w):
        F=jax.vmap(Hr)(p[:4*m].reshape(m,4)); L=jnp.zeros(m); i=4*m
        while F.shape[0]>1:
            k=F.shape[0]//2; s=p[i:i+5*k].reshape(k,5); i+=5*k; t=.5+.5*jnp.sin(s[:,0])
            l=jax.vmap(lambda D,q:loss(D,q,w))(F[0::2]-F[1::2],s[:,1:]); tt=t[:,None,None,None,None]
            L=t*L[0::2]+(1-t)*L[1::2]+t*(1-t)*l; F=tt*F[0::2]+(1-tt)*F[1::2]
        return -(L[0]+loss(F[0],p[i:i+4],w))/1.2      # last term: thin layers inserted into an isotropic material
    return jax.jit(jax.value_and_grad(f)),4*m+5*(m-1)+4
fs={d:make(d) for d in (2,3,4)}; rng=np.random.default_rng(3)
def split(p,d):
    m=2**d; q=np.repeat(p[:4*m].reshape(m,4),2,0)+rng.normal(size=(2*m,4))*.15
    s=np.concatenate([rng.normal(size=(m,1)),rng.normal(size=(m,4))],1); return np.concatenate([q.ravel(),s.ravel(),p[4*m:]])
def opt(d,p,w,it=1500):
    s=minimize(lambda x:tuple(np.asarray(v,float) for v in fs[d][0](x,w)),p,jac=True,method='L-BFGS-B',options=dict(maxiter=it,maxfun=2*it)); return -float(s.fun),s.x
if __name__=='__main__':
    print('   r      w0       w1       w2     | best with 4, 8, 16 grains')
    for r in (1.,2.,3.,4.):
        w=jnp.array(wts(r)); pool=sorted([opt(2,rng.normal(size=fs[2][1]),w,600) for _ in range(40)],key=lambda z:-z[0])[:4]; out=[pool[0][0]]
        for d in (3,4):
            c=[opt(d,split(p,d-1),w) for _,p in pool for _ in range(3)]
            if d==3: c+=[opt(d,rng.normal(size=fs[d][1]),w) for _ in range(12)]
            pool=sorted(c,key=lambda z:-z[0])[:3]; out.append(pool[0][0])
        print('%4.1f %.6f %.6f %.6f | %s'%((r,)+tuple(wts(r)[:3])+('  '.join('%.6f'%v for v in out),)),flush=True)
