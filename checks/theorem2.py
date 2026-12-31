# exact checks for Theorem 1.2 (x=1): the two-grain laminate of Section 4.2 for general a, y
import sympy as sp
R=sp.Rational; a,m,y,t=sp.symbols('a m y t',positive=True)
s2,s3,s6=sp.sqrt(2),sp.sqrt(3),sp.sqrt(6)
def E(i,j):
    M=sp.zeros(3); M[i,j]+=R(1,2); M[j,i]+=R(1,2); return M*(s2 if i!=j else 1)
B=[sp.eye(3)/s3,sp.diag(1,-1,0)/s2,sp.diag(-1,-1,2)/s6,E(1,2),E(0,2),E(0,1)]
ip=lambda A,C: sum(A[i,j]*C[i,j] for i in range(3) for j in range(3))
def rep(P): return sp.Matrix(6,6,lambda p,q: sp.nsimplify(sp.simplify(ip(B[p],P*B[q]*P.T))))
def N(n): return sp.Matrix(6,3,lambda p,k: sum(B[p][i,k]*n[i] for i in range(3)))
C0=sp.diag(a,1,1,y,y,y)
def crystal(X,Z):
    Y=Z.cross(X); Q=rep(sp.Matrix.vstack(X.T,Y.T,Z.T)); return (Q*C0*Q.T).applyfunc(sp.expand)
A1=crystal(sp.Matrix([1,-1,0])/s2,sp.Matrix([0,0,1])); A2=crystal(sp.Matrix([1,0,-1])/s2,-sp.Matrix([1,0,1])/s2)
f=R(1,3); NX,NZ=N((1,0,0)),N((0,0,1)); D=A1-A2
f_=lambda M: M.applyfunc(sp.factor)
K=f_((1-f)*(NX.T*A1*NX)+f*(NX.T*A2*NX)); Y=f_(NX.T*D)
A=f_(f*A1+(1-f)*A2-f*(1-f)*Y.T*f_(K.inv())*Y)
G=sp.diag(a,2*m,2*m,2*m,2*m,2*m); D=f_(A-G); Y=f_(NZ.T*D); Ki=f_(f_(NZ.T*A*NZ).inv())
tr=sp.factor(sum(D[i,i] for i in range(1,6))-sum(sp.together((Y.T*Ki*Y)[i,i]) for i in range(1,6)))
num,den=sp.fraction(tr); 
num=sp.expand(num); P=8*(y+2)*(2*a**2*(y+2)+a*(5*y**2+19*y+6)+2*y**3+19*y**2+15*y)*m**2+6*y*(y+2)*(2*a**2+a*(y-1)-2*y**2-6*y)*m \
  -3*y*(a**2*(2*y**2+12*y+4)+a*(3*y**3+29*y**2+26*y+2)+12*y**3+32*y**2+4*y)
ok=[sp.expand(num+P)==0, sp.expand(den-3*y*(y+2)*(a+2*y)*(2*a+y+3))==0]; print('trace = -P/(3y(y+2)(a+2y)(2a+y+3)):',ok); assert all(ok)
Pinf=8*(y+2)**2*m**2+6*y*(y+2)*m-3*y*(y**2+6*y+2)
up=(sp.sqrt(3*y*(8*y**2+51*y+16))-3*y)/(8*(y+2))
ok=[sp.expand(sp.Poly(sp.expand(P),a).LC()-2*Pinf)==0, sp.simplify(Pinf.subs(m,up))==0]; print('limit polynomial and its root:',ok); assert all(ok)
# x<=y<=2x: y=4s^2/(3-s), 3/4<=s<=1; L = lower bound, W = Voigt-Reuss
s=sp.symbols('s'); Y=4*s**2/(3-s); L=s*(2*s+1)/(s+3); W=(2+3*Y)/10-R(5,2)*Y/(2*Y+3)
ok=[sp.simplify((5*(1+s)*(Y+s)/(3+2*Y+5*s)-s)/2-L)==0, sp.simplify(4*s**2+Y*s-3*Y)==0]; print('lower bound in terms of s:',ok); assert all(ok)
def positive(q,zero):       # q>=0 on [3/4,1]; 'zero' = known factor that vanishes only at the end points
    n,d=sp.fraction(sp.factor(q)); r=sp.Poly(sp.cancel(n/zero),s); dd=sp.Poly(d,s)
    return r.count_roots(R(3,4),1)==0 and dd.count_roots(R(3,4),1)==0 and q.subs(s,R(9,10))>0
Q=lambda t: Pinf.subs({m:t,y:Y},simultaneous=True)
ok=[positive(-Q(L),(4*s-3)**2*(s-1)**2), positive(Q(L+R(1,20000)),sp.Integer(1)), positive(Q(L+W/100),(4*s-3)**2)]
print('L <= upper bound <= L+1/20000 and <= L+(Voigt-Reuss)/100 for 1<=y<=2:',ok); assert all(ok)
print('upper bound for a -> infinity:')
for v in (R(1,2),R(4,5),R(6,5),R(3,2),2,3,5): print('%4s  %.6f'%(v,up.subs(y,v)))
# y=2
num2=(64*a**2+512*a+976)*m**2+(24*a**2+12*a-240)*m-(54*a**2+291*a+348)
ok=[sp.expand(P.subs(y,2)-4*num2)==0, sp.expand(num2.subs(m,R(3,4))-(6*a+21))==0, sp.diff(num2,m).subs(m,R(3,4))==120*a**2+780*a+1224]
print("y=2: polynomial, value 6a+21 and derivative at 3/4:",ok); assert all(ok)
x,y,s=1,2,sp.symbols('s'); t0=5*(x+s)*(y+s)/(3*x+2*y+5*s)-s; q=4*s**3-(2*x+y)*s**2-2*y*(x+y)*s+3*x*y**2
r1=(3*x+4*y+7*s)/(3*x*y-y*s-4*s**2); r2=(5*x*y+2*y**2+2*(x-y)*s-7*s**2)/q
ok=[sp.diff(t0,s).subs(s,1)==R(1,24),sp.simplify(r1-(11+7*s)/(2*(1-s)*(3+2*s)))==0,
    sp.simplify(r2-(18-2*s-7*s**2)/(4*(1-s)*(3-s**2)))==0,sp.limit(R(4,3)*(1-s)*r1,s,1)==R(12,5),sp.limit(R(4,3)*(1-s)*r2,s,1)==R(3,2)]
print("t0'(1), rho1, rho2, leading terms:",ok); assert all(ok)
print('ALL EXACT CHECKS PASSED')
