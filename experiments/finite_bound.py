"""Closed-form lower bound for finite a (x=1): largest t0(s)/2 with Theta(s)<=a. Compared with the semidefinite bound,
Titov's estimate (10) and the averages. Floating point."""
import numpy as np, warnings; warnings.filterwarnings('ignore')
def t0(s,y): return 5*(1+s)*(y+s)/(3+2*y+5*s)-s
def q(s,y): return 4*s**3-(2+y)*s**2-2*y*(1+y)*s+3*y*y
def theta(s,y):
    t=t0(s,y); d=5*(y-s*s)*(y-s)/(2*(1+y+2*s)*(y-s)+y-s*s)
    th=max(2*s*(6*t+41*s)/(3*(3*t-2*s)),25*s/12+15*s*s/(4*d))
    return th+4*s*s/3*max((3+4*y+7*s)/(3*y-y*s-4*s*s),(5*y+2*y*y+2*s-2*s*y-7*s*s)/q(s,y))
def smax(y):
    r=np.roots([4,-(2+y),-2*y*(1+y),3*y*y]); r=r[abs(r.imag)<1e-9].real
    return min(1,(np.sqrt(y*y+48*y)-y)/8,min(r[r>0]))
def bound(a,y):
    S=smax(y)
    if y>2 and a>=a0(y): return t0(1,y)/2,1.
    lo,hi=0.,S*(1-1e-12)
    for _ in range(100):
        m=(lo+hi)/2; lo,hi=(m,hi) if theta(m,y)<=a else (lo,m)
    return t0(lo,y)/2,lo
def a0(y): return 2*(34+13*y)/(3*(2*y-1))+4*(5+2*y)/(3*(y-2))
def titov(a,y):
    s=(2+3/y)/5; V=2*(1-s)**2+3*(1/y-s)**2; M=1/min(a,1,y); g=(-25*M+np.sqrt(625*M*M+80*V))/40; return 1/(2*(s-g))
if __name__=='__main__':
    from cubic_min_shear import lower
    for y in (.1,.5,.8,1.2,1.7,2,2.5,4,10):   # theta increasing in s ?
        S=smax(y); v=[theta(s,y) for s in np.linspace(1e-4,S*.9999,4000)]; assert np.all(np.diff(v)>0)
    print('threshold a0 for y=2.2,2.5,3,4,6,8,10:',[round(a0(y),2) for y in (2.2,2.5,3,4,6,8,10)])
    print('comparison with (10) for small a: a, y, (10), closed'); 
    for a in (.5,.75,1,1.25,1.5,2):
        for y in (.8,1.2,2,4): print('%5.2f %4.1f  %.6f  %.6f  %s'%(a,y,titov(a,y),bound(a,y)[0],'closed larger' if bound(a,y)[0]>titov(a,y) else '(10) larger'))
    A=np.geomspace(1.5,1e3,60); Y=[v for v in np.geomspace(.05,20,60) if abs(v-1)>.02]
    print('a in [1.5,1000], y in [0.05,20]: cases with (10) larger:',sum(titov(a,v)>=bound(a,v)[0] for a in A for v in Y),'of',len(A)*len(Y))
    print(' a    y    Reuss   (10)    closed  SDP     Voigt')
    for a in (3,5,10,20,50,100):
        for y in (.3,.5,1.5,2,3,4,8):
            print('%4g %4.1f  %.4f  %.4f  %.4f  %.4f  %.4f'%(a,y,2.5/(2+3/y),titov(a,y),bound(a,y)[0],lower(a,1,y),(2+3*y)/10))
