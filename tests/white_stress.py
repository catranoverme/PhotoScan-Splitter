"""Random layouts where most prints fade to white along one side, with random edge shadows."""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from white_edge import scan
from detector import detect_photos
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
sizes = [(6, 4), (4, 6), (5, 3.5), (3.5, 5), (3.5, 2.5)]
N, ok, worst = 30, 0, []
for t in range(N):
    for _ in range(300):
        n = rng.integers(2, 5); lay, boxes = [], []
        for i in range(n):
            pw, ph = sizes[rng.integers(len(sizes))]; ang = rng.uniform(-7, 7)
            r = np.deg2rad(abs(ang)); bw = pw*np.cos(r)+ph*np.sin(r); bh = pw*np.sin(r)+ph*np.cos(r)
            cx, cy = rng.uniform(bw/2+0.1, 8.4-bw/2), rng.uniform(bh/2+0.1, 11.6-bh/2); g = rng.uniform(0.08, 0.4)
            b = (cx-bw/2-g, cy-bh/2-g, cx+bw/2+g, cy+bh/2+g)
            if any(not (b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3]) for o in boxes): break
            side = [None, "t", "b", "l", "r"][rng.integers(5)]
            boxes.append(b); lay.append((pw, ph, cx, cy, ang, side, rng.uniform(0.2, 0.45)))
        if len(lay) == n: break
    shadow = int(rng.choice([0, 3, 6, 12, 25]))
    bed, truth = scan(lay, shadow)
    d = detect_photos(bed)
    if len(d) != len(lay):
        worst.append((t, shadow, f"{len(d)}/{len(lay)} found")); continue
    got = sorted(x.image.shape[0]*x.image.shape[1] for x in d); exp = sorted(truth)
    r = [g/e for g, e in zip(got, exp)]
    good = all(0.94 < x < 1.04 for x in r)
    ok += good
    if not good: worst.append((t, shadow, [round(x, 2) for x in r]))
print(f"{ok}/{N} scans with every print within -6%..+4% of true size")
for w in worst: print("  ", w)
