"""Independent half-rate certificate. Python 3.9+, no third party modules."""
from fractions import Fraction as F
from functools import lru_cache
from math import comb, lcm, prod, floor
from pathlib import Path
from csv import reader

def table(file):
    with Path(__file__).with_name(file).open() as infile:
        return [tuple(map(int,r)) for r in reader(infile)]

# order -> (scaled multiplicity, excess over 1/2 in units of 10^-5, q, P)
params={18:(630002,14700,5,10),35:(669996,13625,7,16),
        56:(733077,12900,9,23),80:(769014,12394,11,32),
        108:(799951,11950,13,41),147:(844932,11550,16,49)}

def configure(order):
    global b,G,T,mb,g,m,R,ep,s,c,u,omega,J,C0,unit,err,q,P
    b=order
    mb,eps,q,P=params[b]
    ep=F(eps,100000)
    integrals.cache_clear()
    G=100000
    T=G*2**72
    g=mb//(b+1)
    m=mb*T//G
    R=F(1,2)
    s=b+1
    c,u=(25,100) if b==80 else (1,4)
    omega=[c+i*u for i in range(s)]
    J=prod(omega)
    C0=2*(b+1)*(b+2)*lcm(*range(1,b+2))**2
    unit=b**b*G**(b+1)*C0
    err=F(1,10**7)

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

def interpolation():
    x,y,v=zip(*table(f'support{b}.csv'))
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
    assert 0<base<eb<ep
    return M,U,V,C,eb

def ceildiv(a,b):return -(-a//b)
def log_bound(f):
    a,r=f.numerator,f.denominator
    if b!=80:
        return 1000*(1+a.bit_length()-r.bit_length())
    k=a.bit_length()-r.bit_length()-90
    v=ceildiv(a,r<<k) if k>=0 else ceildiv(a<<(-k),r)
    return k*1000+(v**1000).bit_length()

def certify(M,mu,n0,sol):
    # Return strict upper bounds on log2 list size * 1000 for all branches
    # at n=n0. Bounds grow by 1000*(s-j) when n doubles (fixed n0).
    assert s<=mu<=M and len(sol)==b
    D=F(M,J*mu)
    bounds=[]
    maxW=max(omega)
    maxL=0
    for j,(a,q,P) in enumerate(sol,1):
        t=s-j
        rho=mu*a//2**36
        assert j<=rho<=mu and q>=2 and P>=1
        L=j*M//rho
        tau,v=ceildiv(L,P),ceildiv(L,q)
        lam=u+tau+v
        B=F(c,ep)+n0*lam*R/(R+ep)
        k=F(1,P)+F(1,q)
        z=lambda i:(u+tau)*i+v*max(0,i-q)
        W=max(omega[-1]+z(2*q-1),(q-1)*lam)
        maxL=max(maxL,L)
        maxW=max(maxW,W)
        assert L>=c and B>=W and B>L
        H=prod(max(1,F(L+(u+tau)*i,c+z(i))) for i in range(1,2*q))
        Tj=1+sum(F(P,P+i) for i in range(q+1,2*q))+t/(q*k)
        for d in range(1,q):
            for l in range(d+1):
                H*=max(1,F(L+l*(u+tau),d*lam))
                Tj+=1/max(d*k,1+F(l,P))
        bounds.append(log_bound(D*H*Tj*B/(B-L)*B**t))
        D*=F(M,mu-rho+1)
    bounds.append(log_bound(D))
    return bounds,maxL,maxW


def rows(order):
    configure(order)
    M,U,V,C,eb=interpolation()
    if b==80:
        assert M==3862139614054300282863484927975
        assert eb==F(1230517868,10**10)
    integrals.cache_clear()
    seed=table('stop80.csv')
    sol=[(seed[(j*80)//b][0],q,P) for j in range(b)]
    for h in range(14,28):
        n=1<<h
        e0=eb-F((10**10*b*G)//(3*mb*n),10**10)
        assert 0<=e0<ep<1-R
        mu=1+m*(ep-e0)//(ep+F(b+2,n))
        bounds,L,W=certify(M,mu,n,sol)
        assert max(L,W,b,omega[-1])<2**30
        z=max(bounds)
        A=n//2+ceildiv(ep.numerator*n,ep.denominator)
        if b==80 and h>=20: assert z<100000*h
        yield f'2,{b},{h},.{50000+params[b][1]},{A},{ceildiv(z,1000)}'

if __name__=='__main__':
    if not __debug__: raise RuntimeError('Run Python with assertions enabled')
    import sys
    if len(sys.argv)==2:
        for row in rows(int(sys.argv[1])): print(row)
    else:
        print('den,b,logn,alpha,A,B')
        for order in params:
            for row in rows(order): print(row)
