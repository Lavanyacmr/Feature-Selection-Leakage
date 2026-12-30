# Issue 1: symbolic check of first-order behaviour, and Issue 6: symbolic comparison with Wray et al. S1
import sympy as sp
S,T,D,p=sp.symbols('S T D p',positive=True);c=sp.symbols('c')
A=S+2*c*T
pub=A*sp.sqrt(p)/(sp.sqrt(2)*D*sp.sqrt(A**2/D+2*A*T/D+T))
k=1-c;B=S+c*T
ex=(B+c*k*T)*sp.sqrt(p)/(sp.sqrt(2)*D*k*sp.sqrt(B**2/D+2*B*k*T/D+k**2*T))
print('at c=0 difference:',sp.simplify(pub.subs(c,0)-ex.subs(c,0)))
dp=sp.simplify(sp.diff(pub,c).subs(c,0));de=sp.simplify(sp.diff(ex,c).subs(c,0))
print('slope published:',sp.factor(dp));print('slope full     :',sp.factor(de));print('slope difference:',sp.factor(sp.simplify(de-dp)))
print('difference at S=0:',sp.simplify((de-dp).subs(S,0)))
V0=S**2/D+2*S*T/D+T
print('V first-order coeff: published',sp.expand(sp.diff(A**2/D+2*A*T/D+T,c).subs(c,0)),'| full',sp.expand(sp.diff(B**2/D+2*B*k*T/D+k**2*T,c).subs(c,0)))
print('numerator expansion full:',sp.expand(B+c*k*T))
