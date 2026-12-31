# symbolic sector weights w_m
import sympy as sp
r=sp.symbols('r',positive=True)
s2,s3,s6=sp.sqrt(2),sp.sqrt(3),sp.sqrt(6)
def E(i,j):
    m=sp.zeros(3); m[i,j]+=sp.Rational(1,2); m[j,i]+=sp.Rational(1,2); return m*(s2 if i!=j else 1)
B=[sp.eye(3)/s3,sp.diag(1,-1,0)/s2,sp.diag(-1,-1,2)/s6,E(1,2),E(0,2),E(0,1)]
W=[]
X=sp.symbols('x y z'); x,y,z=X
quart={0:35*z**4-30*z**2*(x**2+y**2+z**2)+3*(x**2+y**2+z**2)**2, 1:sp.expand(x*z*(7*z**2-3*(x**2+y**2+z**2))), 2:sp.expand((x**2-y**2)*(7*z**2-(x**2+y**2+z**2))),3:sp.expand((x**3-3*x*y**2)*z),4:sp.expand(x**4-6*x**2*y**2+y**4)}
for m,q in quart.items():
    q=sp.expand(q)
    T=lambda i,j,k,l: sp.diff(q,X[i],X[j],X[k],X[l])/24
    Q=sp.zeros(6)
    F={(i,j,k,l):T(i,j,k,l) for i in range(3) for j in range(3) for k in range(3) for l in range(3)}
    for a in range(6):
        for b in range(6):
            Q[a,b]=sp.nsimplify(sp.simplify(sum(B[a][i,j]*F[i,j,k,l]*B[b][k,l] for i in range(3) for j in range(3) for k in range(3) for l in range(3))))
    N=sp.Matrix(6,3,lambda a,k: B[a][2,k])
    G=sp.diag(r,1,1,1,1,1); K=(N.T*G*N).inv(); Y=N.T*Q
    w=sp.factor(sp.simplify((Y.T*K*Y).trace()/(Q.T*Q).trace())); print(m,w); W.append(w)
want=[4*(4*r+17)/(35*(r+2)),(7*r+26)/(14*(r+2)),(4*r+11)/(7*(r+2)),sp.Rational(1,2),0]
ok=all(sp.simplify(u-v)==0 for u,v in zip(W,want)); print('weights as in the paper:',ok)
d=[sp.factor(want[2]-want[k]) for k in (0,1,3)]; print('w2-w0, w2-w1, w2-w3 =',d)
# H and the rotation R by 90 degrees about (1,1,0)
R=sp.Rational; H=sp.diag(0,R(3,5),R(3,5),-R(2,5),-R(2,5),-R(2,5))
n=sp.Matrix([1,1,0])/s2; c=sp.Matrix([[0,-n[2],n[1]],[n[2],0,-n[0]],[-n[1],n[0],0]]); P=n*n.T+c
ip=lambda A,C: sum(A[i,j]*C[i,j] for i in range(3) for j in range(3))
Q=sp.Matrix(6,6,lambda p,q: sp.simplify(ip(B[p],P*B[q]*P.T))); RH=sp.simplify(Q*H*Q.T)
hh=(H*H).trace(); lam=sp.simplify((H*RH).trace()/hh); print('|H|^2 =',hh,' lambda =',lam)
N2=sp.Matrix(6,3,lambda a,k: sum(B[a][i,k]*n[i] for i in range(3))); K=(N2.T*sp.diag(r,1,1,1,1,1)*N2).inv(); Y=N2.T*(H-RH)
v=sp.simplify((Y.T*K*Y).trace()/((H-RH)**2).trace()-want[2]); print('H-RH has loss factor w2:',v==0)
assert ok and hh==R(6,5) and lam==-R(11,24) and v==0
print('ALL EXACT CHECKS PASSED')
