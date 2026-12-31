"""Second-order expansion of the minimum shear modulus of cubic polycrystals near x=y (a=3K, r=a/(2mu)).
Compares the formula with the SDP lower bound and with the 90-degree [110] thin-layer path."""
import numpy as np, jax, jax.numpy as jnp
from cubic_min_shear import rep,rot,ins,lower,search
from scipy.integrate import solve_ivp
w=lambda r:max((16+36/(r+2))/35,.5+6/(7*(r+2)),(4*r+11)/(7*(r+2)))
n=np.array([1,1,0])/2**.5; P=rep(rot(jnp.array([np.cos(np.pi/4),*(np.sin(np.pi/4)*n)]))); nj=jnp.array(n)
@jax.jit
def rhs(a,x,y):
    G=jnp.diag(jnp.array([a,x,x,y,y,y])); M=ins(P@G@P.T,G,nj); return jnp.array([(M[1,1]+M[2,2])/2,(M[3,3]+M[4,4]+M[5,5])/3])
def path(a,x,y): return solve_ivp(lambda t,z:np.array(rhs(a,z[0],z[1])),(0,200),[x,y],rtol=1e-11,atol=1e-13,method='DOP853').y[0,-1]/2
for a in (1,3,5,20,1e4):
    for e in (.02,-.02,.01):
        y=1+e; V=(2+3*y)/10; f=V-.12*w(a/(2*V))*e*e/(2*V)
        print('a=%g y=%.2f  (formula-lower)/(x-y)^2 = %.1e   (path-formula)/(x-y)^2 = %.1e'%(a,y,(f-lower(a,1,y))/e**2,(path(a,1.,y)-f)/e**2))
print('deeper laminates, gap/(V-R) for depth 1,2,3')
for a,y in ((1e4,1.2),(1e4,1.5),(1e4,1.8),(5,1.5),(1,1.5),(1e4,.8),(1e4,2.5)):
    V=(2+3*y)/10;R=2.5/(2+3/y);lo=lower(a,1,y);mu=V*.99999;o=[]
    for d,ns in ((1,25),(2,30),(3,12)): mu=search(d,a,1,y,mu,ns,11); o.append('%.1e'%((mu-lo)/(V-R)))
    print(a,y,o,flush=True)
