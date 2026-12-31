"""Cubic crystal with eigenvalues a=3K (hydrostatic), x (mult 2), y (mult 3).
lower(a,x,y): lower bound on the smallest isotropic shear modulus (translation method, SDP, floating point).
search(...):  upper bound on it, by thin-layer insertion of optimised laminates into an isotropic polycrystal.
Needs numpy scipy cvxpy clarabel jax.   Run: python3 cubic_min_shear.py"""
import numpy as np, jax, jax.numpy as jnp, cvxpy as cp, time
jax.config.update('jax_enable_x64',True)
from scipy.optimize import minimize, brentq
s2,s3,s6=np.sqrt([2,3,6])
def E(i,j):
    m=np.zeros((3,3)); m[i,j]+=.5; m[j,i]+=.5; return m*(s2 if i!=j else 1)
B=np.array([np.eye(3)/s3,np.diag([1,-1,0])/s2,np.diag([-1,-1,2])/s6,E(1,2),E(0,2),E(0,1)])
def rot(q):
    q=q/jnp.sqrt(jnp.sum(q**2)+1e-30); w,x,y,z=q
    return jnp.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
def rep(R): return jnp.einsum('aij,ik,bkl,jl->ab',B,R,B,R,optimize=True)
def Nm(n):
    n=n/jnp.sqrt(jnp.sum(n**2)+1e-30); return jnp.einsum('aij,i,kj->ak',B,n,jnp.eye(3))
def lam(A,C,n,f):                       # laminate, fraction f of A
    N=Nm(n); D=A-C; K=(1-f)*(N.T@A@N)+f*(N.T@C@N); X=N.T@D
    return f*A+(1-f)*C-f*(1-f)*X.T@jnp.linalg.solve(K,X)
def ins(A,G,n):                         # derivative of lam at f=0
    N=Nm(n); D=A-G; X=N.T@D; return D-X.T@jnp.linalg.solve(N.T@A@N,X)
def cubic(a,x,y): return np.diag([a,x,x,y,y,y]).astype(float)
def iso(a,mu): return jnp.diag(jnp.array([a]+[0]*5))+2*mu*jnp.diag(jnp.array([0.]+[1.]*5))
# --- lower bound: SO(3)-invariant T on Sym3 (x) dev, T>=0 on compatible fields, T<=C(x)I; then 10 mu >= v.T.v
gens=[]
for k in range(3):
    W=np.zeros((3,3)); i,j=(k+1)%3,(k+2)%3; W[i,j]=-1; W[j,i]=1
    gens.append(np.array([[np.sum(B[p]*(W@B[q]-B[q]@W)) for q in range(6)] for p in range(6)]))
I5=np.eye(5); LL=[np.kron(g,I5)+np.kron(np.eye(6),g[1:,1:]) for g in gens]
hproj=np.kron(np.diag([1.,0,0,0,0,0]),I5); wL,VL=np.linalg.eigh(-sum(l@l for l in LL)+100*hproj)
Ps=[(lambda U:U@U.T)(VL[:,abs(wL-l*(l+1))<1e-6]) for l in range(5)]
Phi=np.zeros((5,30))
for p in range(1,6):
    for i in range(1,6): Phi[:,p*5+i-1]=np.einsum('aij,ij->a',B,(B[p]@B[i]+B[i]@B[p])/2)[1:]
X=np.hstack([np.eye(5),np.zeros((5,25))]).T@Phi; X=X+X.T; X*=3/np.linalg.norm(X)
basis=Ps+[hproj,X]
QN,_=np.linalg.qr(np.array(Nm(jnp.array([0.,0,1])))); WC=np.kron(QN,I5); v=np.eye(6)[:,1:].reshape(30)
def lower(a,x,y):
    t=cp.Variable(7); T=sum(t[k]*basis[k] for k in range(7)); C=np.kron(cubic(a,x,y),I5); A=WC.T@T@WC
    pr=cp.Problem(cp.Maximize(v@T@v/10),[(A+A.T)/2>>0,(C-T+(C-T).T)/2>>0])
    pr.solve(solver=cp.CLARABEL,tol_gap_abs=1e-10,tol_gap_rel=1e-10,tol_feas=1e-10); return pr.value
# --- construction
def make(depth):
    nl=2**depth
    def tree(p,C0):
        q=p[:4*nl].reshape(nl,4); r=p[4*nl:4*nl+4*(nl-1)].reshape(nl-1,4); L=[]
        for i in range(nl): P=rep(rot(q[i])); L.append(P@C0@P.T)
        k=0
        while len(L)>1:
            M=[]
            for i in range(0,len(L),2): M.append(lam(L[i],L[i+1],r[k,:3],jax.nn.sigmoid(r[k,3]))); k+=1
            L=M
        return L[0]
    def val(p,mu,C0):
        G=iso(C0[0,0],mu); A=tree(p,C0); return jnp.trace(ins(A,G,p[-3:])[1:,1:]),jnp.sqrt(jnp.sum((A-G)**2))
    obj=lambda p,mu,C0:(lambda t:t[0]/(t[1]+1e-9))(val(p,mu,C0))
    return jax.jit(jax.value_and_grad(obj)),jax.jit(lambda p,mu,C0:val(p,mu,C0)[0]),4*nl+4*(nl-1)+3
def search(depth,a,x,y,mu,starts,seed=0):
    vg,tr,npar=make(depth); rng=np.random.default_rng(seed); best=None; C0=jnp.array(cubic(a,x,y))
    for k in range(1,starts+1):
        p=rng.normal(size=npar)
        if best is not None and k%3==0: p=best+.3*rng.normal(size=npar)
        for it in range(6):
            r=minimize(lambda q:tuple(map(np.asarray,vg(q,mu,C0))),p,jac=True,method='L-BFGS-B',options=dict(maxiter=400))
            if r.fun>-1e-9: break
            g=lambda m:float(tr(r.x,m,C0)); st=1e-4
            while g(mu-st)<0 and st<.2: st*=2
            new=brentq(g,mu-st,mu,xtol=1e-11) if g(mu-st)>0 else mu-st   # still improving at mu-st: step there and repeat
            if new<mu-1e-10: mu=new; best=r.x; p=r.x
            else: break
    return mu
if __name__=='__main__':
    print('closed form x(x+4y)/(8x+2y) vs SDP, a=1e5'); 
    for y in (2,3,10): print(y,lower(1e5,1,y),(1+4*y)/(8+2*y))
    for a,x,y in ((100,1,2),(1e5,1,2),(4,2,3),(3,1,4),(3,4,1)):
        V=(2*x+3*y)/10; mu=V*.9999; o=[]
        for d,ns in ((0,20),(1,40),(2,40),(3,20)): mu=search(d,a,x,y,mu,ns); o.append(round(mu,7))
        print((a,x,y),'Reuss %.6f'%(2.5/(2/x+3/y)),'lower %.7f'%lower(a,x,y),'constructions',o,'Voigt',V,flush=True)
