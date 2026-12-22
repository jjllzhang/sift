"""Exact finite-length certificates for the three lower rates.
Requires CPython 3.9 or newer. No external dependencies.
Run python -B verify.py to print the bound table, and compare against table.csv.
"""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, lcm, prod, floor
from pathlib import Path
import json

def set_params(den,b0,mb0):
    global b,G,T,mb,m,g,R,s,c,u,omega,J,C0,unit,err
    b=b0
    G=100000
    T=G*2**72
    mb=mb0
    g=mb//(b+1)
    m=mb*T//G
    R=F(1,den)
    s=b+1
    c,u=1,4
    omega=[c+i*u for i in range(s)]
    J=prod(omega)
    C0=2*(b+1)*(b+2)*lcm(*range(1,b+2))**2
    unit=b**b*G**(b+1)*C0
    err=F(1,10**7)
    integrals.cache_clear()
    assert s<=m<T*12 and R*n_min>=1

# H at a point (x,y) evaluates the scaled kernel H(x/G,y/G).
# Return exact integrals of H, xH, P on [l/G,r/G] after multiplying
# by unit, unit*G, unit*G.  X=(offset+dx*t)/G and Y=(y-dy*t)/G
# are the two arguments at t=G*x. All divisions below are exact.
@lru_cache(None)
def integrals(l,r,offset,dx,y,dy=0):
    h=xh=p=0
    for a in range(b+1):
        z=y-a*offset
        v=dy+a*dx
        assert offset+dx*l>0 and 0<=v<=b+1
        if z<=v*l: break
        coeff=(-1)**a*comb(b,a)
        if not v:
            val=z**b*C0
            h0=val*(r-l)
            xh0=h0*(l+r)//2
            p0=h0*z//(b+1)
        else:
            A=z-v*l
            B=max(z-v*r,0)
            tA=A**(b+1)
            tB=B**(b+1)
            h0=(tA-tB)*C0//(v*(b+1))
            h1=(A*tA-B*tB)*C0//(v*(b+2))
            xh0=(z*h0-h1)//v
            p0=h1//(b+1)
        h+=coeff*h0
        xh+=coeff*xh0
        p+=coeff*p0
    assert min(h,xh,p)>=0
    return h,xh,p

def interpolation(rows):
    x,y,v=zip(*rows)
    N=len(x)-1
    assert g*(b+1)*T//G==m and m%(b+1)==0
    assert 15<=b<=600 and 1<=N<=250 and 0<mb<=11*G and mb==g*(b+1)
    assert g<x[0] and x[-1]<=13*G and all(l<r for l,r in zip(x,x[1:]))
    assert all(0<=v0<=b*G for v0 in y+v)
    eta=F(61000*(600+180300+4),T)
    assert 13*((4+250*(2*624+4))*eta+F(1,T))<err
    M=max(c*(r*T//G-1)+u*w*T//G for r,w in zip(x[1:],y))
    U=V=C=0
    for i,(l,r) in enumerate(zip(x,x[1:])):
        z=v[i]
        def get(offset,dx,y0,dy=0):return integrals(l,r,offset,dx,y0,dy)
        C+=get(0,1,z+mb,1)[2]+get(-g,1,z)[2]-get(-g,1,z+g,1)[2]-get(0,1,z)[2]
        # Telescope consecutive equal minima among y_{ij}.
        j=i
        while j>=0:
            t=j
            w=y[j]
            while t and y[t-1]>=w:t-=1
            def diff(z0):
                top=get(0,1,z0) if j==i else get(x[j+1],0,z0)
                bot=get(x[t],0,z0)
                return tuple(a-bb for a,bb in zip(top,bot))
            h,xh,p=diff(w)
            U+=h
            V+=xh
            if w>z:C+=(w-z)*h-p+diff(z)[2]
            j=t-1
    U,V,C=F(U,unit),F(V,unit*G),F(C,unit*G)
    assert U>err+39*F(51,100)**b
    assert F(1,2)+F(b+1,2*T)<F(51,100)
    base=(R*V+C+err)/(F(mb,G)*U)-R
    eb=F(1+floor(base*10**10),10**10)
    assert 0<base<eb<1-R
    return M,U,V,C,eb

def ceildiv(a,b):return -(-a//b)
@lru_cache(None)
def pre(q,P):
    k=F(1,P)+F(1,q)
    T0=1+sum(F(P,P+i) for i in range(q+1,2*q))
    for d in range(1,q):
        for l in range(d+1):
            T0+=1/max(d*k,1+F(l,P))
    return T0,1/(q*k)

def log_strict(x,y):
    """Smallest e with x/y < 2^e; x,y positive."""
    d=x.bit_length()-y.bit_length()
    return d+int((x<<max(0,-d)) >= (y<<max(0,d)))

def bound(M,mu,n,stops,ep):
    assert s<=mu<=M and len(stops)==b
    assert 1<=c and 1<=u and M>=1 and n<=p
    dn,dd=M,J*mu
    B0,B1=F(c,ep),n*R/(R+ep)
    # dn/dd = D_j/J. B = n B_j = r/d. Include the full b+1 stopping terms.
    ans=0
    assert max(omega[-1],b,n*R-1)<p
    for j,(a,q,P) in enumerate(stops,1):
        t=s-j
        rho=mu*a//2**36
        assert j<=rho<=mu and q>=2 and P>=1
        L=j*M//rho
        tau,v=ceildiv(L,P),ceildiv(L,q)
        lam=u+tau+v
        B=B0+lam*B1
        r,d=B.numerator,B.denominator
        W=max(omega[-1]+(u+tau)*(2*q-1)+v*(q-1),(q-1)*lam)
        assert c<=L<B and W<=B and max(W,L//c)<p
        assert max(W,L//c,b,omega[-1],n*R-1)<2**30
        hn,hd=1,1
        for i in range(1,2*q):
            x=L+(u+tau)*i
            y=c+(u+tau)*i+v*max(0,i-q)
            if x>y: hn*=x; hd*=y
        for i in range(1,q):
            for l in range(i+1):
                x=L+l*(u+tau)
                y=i*lam
                if x>y: hn*=x; hd*=y
        h0,h1=pre(q,P)
        Tj=h0+h1*t
        num=dn*hn*Tj.numerator*r**(t+1)
        den=dd*hd*Tj.denominator*(r-L*d)*d**t
        ans=max(ans,log_strict(num,den))
        dn*=M
        dd*=mu-rho+1
    return max(ans,log_strict(dn,dd))

p=2**64-2**32+1
n_min=1<<10
def run():
    # Every prime divisor of p is 1 mod 2**32 by the first check.
    assert pow(7,(p-1)//2,p)==p-1 and 2**64>p
    assert (p-1)%2**32==0 and (p-1)%2**33!=0
    data=json.loads(Path(__file__).with_name("parameters.json").read_text())
    print("den,b,logn,alpha,A,B")
    assert len(data['points'])==18
    assert {(t[0],t[1]) for t in data['points']}=={(d,k) for d in (4,8,16) for k in (15,24,36,54,81,110)}
    for den,b0,mb0,a,points in data['points']:
        set_params(den,b0,mb0)
        M,U,V,C,eb=interpolation(points)
        if b==81:
            stops=data['stops']
        else:
            q,P={15:(5,9),24:(6,12),36:(7,16),54:(9,22),110:(13,36)}[b]
            stops=[(945*2**36//1000,q,P)]*b
        ep=F(a)-R
        assert 0<eb<ep<1-R and 1<=den<=n_min
        for h in range(10,28):
            n=1<<h
            assert n%den==0 and n>=n_min
            A=ceildiv(F(a).numerator*n,F(a).denominator)
            e0=eb-F((10**10*b*G)//(3*mb*n),10**10)
            assert 0<e0<ep and n*R < A <= n
            # The derivative contribution W/n is used directly in (4).
            mu=1+(m*(ep-e0)//(ep+F(b+2,n)))
            B=bound(M,mu,n,stops,ep)
            print(den,b,h,a,A,B,sep=',')
if __name__=='__main__':
    if not __debug__: raise RuntimeError("Run with assertions enabled")
    run()
