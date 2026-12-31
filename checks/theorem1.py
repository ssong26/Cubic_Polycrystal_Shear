"""Theorem 1.1, exact: the form T on Sym(3)(x)D with hydrostatic coupling; its blocks on compatible modes; the
determinant of C(x)I - T; the case s=x. Unnormalised bases: b (Sym3), n=e3."""
import sympy as sp
R=sp.Rational; K=sp.kronecker_product; I5=sp.eye(5); ok=[]
def say(t,v): ok.append(bool(v)); print(t+':',bool(v))
def S(i,j): m=sp.zeros(3); m[i,j]=1; m[j,i]=1; return m
b=[sp.eye(3),sp.diag(1,-1,0),sp.diag(-1,-1,2),S(1,2),S(0,2),S(0,1)]; g=[3,2,6,2,2,2]; W=[]
for (i,j) in ((1,2),(2,0),(0,1)):
    w=sp.zeros(3); w[i,j]=-1; w[j,i]=1; W.append(w)
A=[sp.Matrix(5,5,lambda p,q:((w*b[q+1]-b[q+1]*w).T*b[p+1]).trace()/sp.Integer(g[p+1])) for w in W]
Cas=-sum(((K(a,I5)+K(I5,a))**2 for a in A),sp.zeros(25)); P=[]
for l in range(5):
    M=sp.eye(25)
    for k in range(5):
        if k!=l: M=M*(Cas-k*(k+1)*sp.eye(25))/sp.Integer(l*(l+1)-k*(k+1))
    P.append(M)
G=sp.diag(*[g[p+1]*g[q+1] for p in range(5) for q in range(5)])
a,x,y,s,t0,t1,th=sp.symbols('a x y s t0 t1 th')
F=sp.zeros(30); F[5:,5:]=G*(t0*P[0]+t1*P[1]+R(4,3)*s*P[2]+s*P[3]-s*P[4])
for i in range(5):
    F[i,i]=3*th*g[i+1]
    for p in range(5):
        for q in range(5):
            v=((b[p+1]*b[q+1]+b[q+1]*b[p+1])/2*b[i+1]).trace()*4*s; F[i,5+5*p+q]=v; F[5+5*p+q,i]=v
# --- compatible modes n=e3; first factor sym(e3 u) or e3 e3 = (b0+b2)/3
e=lambda p,q: sp.Matrix(30,1,lambda i,_:1 if i==5*p+q else 0); nn=lambda q:(e(0,q)+e(2,q))/3
modes=[[e(4,3)+e(3,2),nn(1)],[e(4,2)-e(3,3)],[e(4,1),e(4,0)+e(3,4),nn(3)],[e(3,1),e(3,0)*-1+e(4,4),nn(2)],
       [e(4,3)-e(3,2),nn(0)],[e(4,2)+e(3,3),nn(4)],[e(4,0)-e(3,4)],[e(4,4)+e(3,0)]]
U=[sp.Matrix.hstack(*m) for m in modes]; allU=sp.Matrix.hstack(*U); say('modes span dimension 15',allU.rank()==15)
B=(allU.T*F*allU).applyfunc(sp.expand); pos=0; diag=True
for m in modes:
    for i in range(pos,pos+len(m)):
        for j in range(15):
            if not pos<=j<pos+len(m) and B[i,j]!=0: diag=False
    pos+=len(m)
say('the eight sectors decouple',diag)
blk=lambda k:(U[k].T*F*U[k]).applyfunc(sp.expand); eq=lambda X,Y: sp.simplify(X-Y)==sp.zeros(*X.shape)
say('M=0 even',eq(blk(0),sp.Matrix([[R(16,15)*(3*t0-2*s),R(8,15)*(3*t0+13*s)],[R(8,15)*(3*t0+13*s),R(4,5)*t0+R(24,5)*s+2*th]])))
say('M=0 odd',eq(blk(1),sp.Matrix([[R(8,5)*(t1+4*s)]])))
M1=R(2,5)*sp.Matrix([[9*t1-4*s,-2*(3*t1-8*s),-(3*t1+2*s)],[-2*(3*t1-8*s),4*(t1+4*s),2*(t1+4*s)],[-(3*t1+2*s),2*(t1+4*s),t1+R(16,9)*s+R(5,3)*th]])
say('M=1, both copies',eq(blk(2),M1) and eq(blk(3),M1))
M2=sp.diag(0,R(2,3)*th-R(8,9)*s); say('M=2, both copies',eq(blk(4),M2) and eq(blk(5),M2))
say('M=3',eq(blk(6),sp.zeros(1)) and eq(blk(7),sp.zeros(1)))
say('det of M=0 even',sp.expand(blk(0).det()-R(32,15)*((3*t0-2*s)*th-R(2,3)*s*(6*t0+41*s)))==0)
say('det of M=1',sp.expand(M1.det()-R(8,125)*R(400,9)*s*(4*(t1-s)*(3*th-4*s)-9*s*(t1+4*s)))==0 and sp.expand(M1[:2,:2].det()-R(4,25)*320*s*(t1-s))==0)
# --- determinant of C(x)I - T
D=[a,x,x,y,y,y]; M=-F
for p in range(6):
    for q in range(5): M[5*p+q,5*p+q]+=D[p]*g[p]*g[q+1]
left=set(range(30)); comps=[]
while left:
    c={left.pop()}; new=set(c)
    while new:
        i=new.pop(); nb={j for j in left if M[i,j]!=0}; left-=nb; c|=nb; new|=nb
    comps.append(sorted(c))
q=4*s**3-(2*x+y)*s**2-2*y*(x+y)*s+3*x*y**2
al=(x+s)*(y+s)-(t0+s)*(3*x+2*y+5*s)/5
E=(a-th)*(3*x*y-y*s-4*s**2)/3-R(4,9)*s**2*(3*x+4*y+7*s)
T2=(a-th)*q/3-R(4,9)*s**2*(5*x*y+2*y**2+2*s*x-2*s*y-7*s**2)
T1=(x*y-s**2)*(y-s)-(t1-s)*(2*(x+y+2*s)*(y-s)+x*y-s**2)/5
from sympy.polys.matrices import DomainMatrix
dom=sp.QQ[a,y,s,t0,t1]; good=len(comps)==4      # x=1 by homogeneity; T enters through a-th, so th=0
for c in comps:
    N=M.extract(c,c).subs({x:1,th:0}); d=dom.to_sympy(DomainMatrix.from_Matrix(N).convert_to(dom).charpoly()[-1])*(-1)**len(c)
    n=sp.prod([g[k//5]*g[k%5+1] for k in c])     # Gram determinant of the basis
    want=(al*(x-s)*E**2 if len(c)==9 else T1*T2).subs({x:1,th:0}); good=good and sp.expand(d-n*want)==0
say('determinant identity, on the four invariant blocks',good)
# --- ordering of x, s1, s2
qq=lambda v: sp.expand(q.subs(s,v))
say('values of q at x, y, s1',sp.expand(qq(x)-x*(x-y)*(2*x-y))==0 and sp.expand(qq(y)-y**2*(y-x))==0 and sp.rem(sp.expand(q-R(3,2)*y*(y-x)*(x-s)),4*s**2+y*s-3*x*y,s)==0)
# --- s=x, y>2x
T0=x*(x+4*y)/(4*x+y); say('t0 at s=x',sp.simplify(5*2*x*(x+y)/(8*x+2*y)-x-T0)==0)
TH=sp.simplify(R(2,3)*x*(6*T0+41*x)/(3*T0-2*x)); say('hydrostatic coefficient at s=x',sp.simplify(TH-2*x*(34*x+13*y)/(3*(2*y-x)))==0)
r1=sp.simplify((R(4,3)*s**2*(3*x+4*y+7*s)/(3*x*y-y*s-4*s**2)).subs(s,x)); r2=sp.simplify((R(4,3)*s**2*(5*x*y+2*y**2+2*s*x-2*s*y-7*s**2)/q).subs(s,x))
w=4*x*(5*x+2*y)/(3*(y-2*x)); say('E and T2 thresholds at s=x agree',sp.simplify(r1-w)==0 and sp.simplify(r2-w)==0)
tt=x*(7*y+2*x)/(2*y+7*x); say('t1 at s=x',sp.simplify(T1.subs(s,x).subs(t1,tt))==0)
cond=sp.simplify((4*(tt-x)*(3*TH-4*x)-9*x*(tt+4*x))*(2*y+7*x)*(2*y-x)/x**2); print('M=1 condition at s=x, times positive factors:',sp.factor(cond))
say('M=1 condition at s=x is a positive multiple of 2y^2+15xy-26x^2',sp.simplify(cond/(2*y**2+15*x*y-26*x**2)).is_number and sp.simplify(cond/(2*y**2+15*x*y-26*x**2))>0)
print('Table 1 (x=1):  y/x  Reuss  Theorem 1.1  Hashin-Shtrikman lower  Voigt')
import math
for yy in (.5,.8,1.2,1.5,2,3,5):
    c=[4,-(2+yy),-2*yy*(1+yy),3*yy*yy]; f=lambda v:((c[0]*v+c[1])*v+c[2])*v+c[3]
    s1=(math.sqrt(yy*yy+48*yy)-yy)/8; k=0.; h=1e-4
    while f(k)>0 and k<9: k+=h
    lo,hi=k-h,k
    for _ in range(60):
        mid=(lo+hi)/2; lo,hi=(mid,hi) if f(mid)>0 else (lo,mid)
    sv=min(1,s1,lo); tt=5*(1+sv)*(yy+sv)/(3+2*yy+5*sv)-sv
    hs=.5+3/(10/(yy-1)+8/5) if yy>1 else yy/2+1/(5/(1-yy)+6/(5*yy))
    print('%.1f  %.5f  %.5f  %.5f  %.5f'%(yy,2.5/(2+3/yy),tt/2,hs,(2+3*yy)/10))
assert all(ok); print('ALL EXACT CHECKS PASSED')
