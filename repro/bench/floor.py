"""Integer checks for the two first-order support inequalities."""
from itertools import combinations_with_replacement
from math import isqrt
if not __debug__:raise RuntimeError('Enable assertions')
def lower_A(n,k):
    a=isqrt(n*(k-1)//2) if k>=3 else k-1
    if n>=8192:
        if 2*k==n:a=max(a,n*685//1000)
        if 4*k==n:a=max(a,n*463//1000)
    return max(k,a+1)

def add(p,q): return tuple(x+y for x,y in zip(p,q))
def integral(r,a):
    # x,y are scaled M,B. h is a common denominator.
    def func(p,low,left,right):
        x,y,h=p
        R=(12*x*h*h-12*x*x*h+8*x**3 if low else 6*x*h*h+h**3)
        if left:R-=2*(h+x-y)**3
        if right:R+=2*(h-x-y)**3
        return 10000*R+r*(12*y*y*x-4*x**3)-a*(24*y*x*h-12*x*x*h)
    # Triangulate along x=1/2 and y=1+-x.
    def cell(tri,depth=0):
        u,v,w=tri
        x,y,h=add(add(u,v),w)
        flags=(2*x<=h,y<=h+x,y<=h-x)
        assert all((h-2*x)*(1 if flags[0] else -1)>=0 and
                   (h+x-y)*(1 if flags[1] else -1)>=0 and
                   (h-x-y)*(1 if flags[2] else -1)>=0 for x,y,h in tri)
        f=lambda u:func(u,*flags)
        for a1,b1,c1 in combinations_with_replacement(tri,3):
            p=f(add(add(a1,b1),c1))-f(add(a1,b1))-f(add(a1,c1))-f(add(b1,c1))+f(a1)+f(b1)+f(c1)
            if p<0:
                assert depth<16
                U,V,W=add(u,u),add(v,v),add(w,w)
                A,B,C=add(u,v),add(v,w),add(w,u)
                return sum(cell(t,depth+1) for t in [(U,A,C),(V,A,B),(W,B,C),(A,B,C)])
        return 1
    tris=[[(0,0),(1,1),(0,2)], [(0,2),(1,1),(1,3)],
          [(0,2),(0,6),(1,6)],[(0,2),(1,6),(1,3)],
          [(1,1),(1,3),(4,6)],[(1,1),(4,6),(6,6)],
          [(1,3),(1,6),(4,6)]]
    return sum(cell([(x,y,2) for x,y in tri]) for tri in tris)

def rank_t(m,M,t):
    assert t>=M
    w=min(M+1,max(0,(m+M-t+1)//2))
    return w*(m+M-t-w+1)

def tri(q):return q*(q+1)//2
def sq(q):return q*(q+1)*(2*q+1)//6
def tent(q):
    if q<1:return 0
    u=q//2
    return 2*sq(u)+tri(u)+(q%2)*(u+1)**2

def rank(m,M,B):
    w=min(M+1,(m+1)//2)
    total=(m+1)*tri(w)-sq(w)+(M+1-w)*((m+1)**2//4)
    t=min(B,max(M,m-M-1))
    return total+(M+1)*((t-M)*m-tri(t)+tri(M))+tent(m+M-t-1)-tent(m+M-B-1)

def test_direct():
    for m in range(1,17):
        for M in range(2*m+1):
            total=0
            for t in range(2*m+1):
                r=sum(max(0,min(m-s,min(t,s)-max(0,t-M)+1)) for s in range(m))
                total+=r
                if t>=M:
                    assert r==rank_t(m,M,t)
                    assert total==rank(m,M,t)

def finite(r,a):
    count=0
    for m in range(1,401):
        for M in range(2*m+1):
            # For t>=M the first differences of margin_t decrease.
            def diff(t):
                return (M+1)*(m*a-r*t)-10000*rank_t(m,M,t)
            def check(B):
                n0=(M+1)*(B+1)-tri(M)
                n1=(M+1)*tri(B)-M*tri(M)+sq(M)
                assert m*a*n0<=r*n1+10000*rank(m,M,B),(r,a,m,M,B)
            check(M)
            l,h=M,2*m
            while l<h:
                t=(l+h)//2
                if diff(t)<diff(t+1):l=t+1
                else:h=t
            if diff(l)>0:
                h=2*m+1
                while h>l+1:
                    t=(l+h)//2
                    if diff(t)>0:l=t
                    else:h=t
                check(l)
            count+=1
    return count

if __name__=='__main__':
    test_direct()
    for r,a,c in [(4997,6862,6885),(2497,4642,4675)]:
        print('Rate, finite, continuous (1e-4)',r,a,c,
              'triangles',integral(r,c),'multiplicity-cap pairs',finite(r,a),flush=True)
