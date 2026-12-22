"""Generate and verify the higher-order grid used by dkt.py."""
from pathlib import Path
import csv, sys
root=Path(__file__).resolve().parent
orders=(2,4,8,16,32,64,128,256)
rates=(2,4,8,16,32,64)
if not __debug__:raise RuntimeError('Enable assertions')

def profiles(h,m=128,B=512,W=8192):
    # DKT (56)-(58), D=k-1 < n/c. Restrict total degree to B.
    p=[1]*(W+m+1)
    for j in range(1,h+1):
        for w in range(j,W+m+1):p[w]+=p[w-j]
    ws=list(range(32,W+1,32))
    U=[sum((m-s+h)//(h+1)*p[w+s] for s in range(m)) for w in ws]
    J=[0]*len(ws)
    H=[0]*len(ws)
    best={c:(1,1,None) for c in rates}
    C=[1]*(W+1)
    for t in range(B+1):
        if t:
            for w in range(t,W+1):C[w]+=C[w-t]
            for w in range(W,t+h-1,-1):C[w]-=C[w-h-t]
        for i,w in enumerate(ws):
            a=C[w]
            J[i]+=a
            H[i]+=a*t
            if t<m:continue
            for c in rates:
                num,den=c*U[i]+H[i],c*m*J[i]
                x,y,_=best[c]
                if num*y<x*den:
                    best[c]=num,den,(h,m,c,w,t,J[i],H[i],U[i])
    return [row for _,_,row in best.values() if row]

def run():
    with (root/'higher.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('h m c W B J H U'.split())
        for h in orders:
            wr.writerows(profiles(h))

def read():
    with (root/'higher.csv').open() as f:
        rows=csv.reader(f)
        assert next(rows)=='h m c W B J H U'.split()
        for row in rows:yield tuple(map(int,row))

def check():
    # Reconstruct counts by reversing the order of the numerator
    # multiplication and denominator division in the generating function.
    rows=list(read())
    assert len(rows)==len(orders)*len(rates)
    for h in orders:
        cases=[q for q in rows if q[0]==h]
        assert sorted(q[2] for q in cases)==list(rates)
        W=max(q[3] for q in cases)
        B=max(q[4] for q in cases)
        assert all(q[1]==128 and 32<=q[3]<=8192 and q[3]%32==0 and 128<=q[4]<=512 for q in cases)
        m=128
        C=[1]*(W+m+1)
        accum=[[0,0,0] for q in cases]
        for t in range(max(B,W+m)+1):
            if t:
                for w in range(W+m,h+t-1,-1):C[w]-=C[w-h-t]
                for w in range(t,W+m+1):C[w]+=C[w-t]
            for i,(_,_,_,w,b,*_) in enumerate(cases):
                if t<=b:
                    accum[i][0]+=C[w]
                    accum[i][1]+=t*C[w]
                if t==W+m:
                    # At this degree all partitions of weight <=W+m are counted.
                    accum[i][2]=sum(C[w+s] for s in range(m) for _ in range(0,m-s,h+1))
        for i,q in enumerate(cases):assert tuple(accum[i])==q[-3:],q
    print('Verified',len(rows),'higher-order profiles.',flush=True)

if __name__=='__main__':
    if '--search' in sys.argv:run()
    check()
