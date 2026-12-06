import sys, os, numpy as np, datetime as dt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_synthetic import make_photo
from datestamp import read_date
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
N=60; ok=wrong=miss=0; errs=[]
for t in range(N):
    d = dt.date(1975,1,1) + dt.timedelta(days=int(rng.integers(0, 365*30)))
    fmt = rng.integers(3); yy=f"{d.year%100:02d}"
    stamp = [f"'{yy} {d.month} {d.day}", f"{d.month} {d.day} '{yy}", f"{d.day} {d.month} '{yy}"][fmt]
    dpi = [300, 600][rng.integers(2)]; pw, ph = [(6,4),(5,3.5),(3.5,2.5)][rng.integers(3)]
    seed=int(rng.integers(1000)); wb=bool(rng.integers(2))
    img = make_photo(int(pw*dpi), int(ph*dpi), seed, stamp, wb)
    k = rng.integers(4); img = np.ascontiguousarray(np.rot90(img, k))
    r = read_date(img, ['YMD','MDY','DMY'][fmt] if len(sys.argv) > 2 else 'auto')
    if r is None: miss+=1; errs.append((stamp,dpi,pw,ph,seed,wb,None))
    elif r.date == d: ok+=1
    else: wrong+=1; errs.append((stamp,dpi,pw,ph,seed,wb,r.text,str(r.date),r.confidence))
print(f"correct {ok}/{N}, wrong {wrong}, not found {miss}")
for e in errs: print("  ",e)
