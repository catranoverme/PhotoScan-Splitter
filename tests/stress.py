import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_synthetic import make_scan
from detector import detect_photos, draw_detections
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
sizes = [(6, 4), (4, 6), (5, 3.5), (3.5, 5), (3.5, 2.5), (4, 4)]
ok = 0; N = 30; fails = []
for t in range(N):
    # random non-overlapping layout on an 8.5 x 11.7 bed with 2-4 prints, gaps 0.05-0.4"
    for attempt in range(200):
        n = rng.integers(2, 5); lay = []; boxes = []
        for i in range(n):
            pw, ph = sizes[rng.integers(len(sizes))]
            ang = rng.uniform(-8, 8)
            r = np.deg2rad(abs(ang)); bw = pw*np.cos(r)+ph*np.sin(r); bh = pw*np.sin(r)+ph*np.cos(r)
            cx, cy = rng.uniform(bw/2+0.1, 8.4-bw/2), rng.uniform(bh/2+0.1, 11.6-bh/2)
            g = rng.uniform(0.05, 0.4)
            b = (cx-bw/2-g, cy-bh/2-g, cx+bw/2+g, cy+bh/2+g)
            if any(not (b[2] < o[0] or b[0] > o[2] or b[3] < o[1] or b[1] > o[3]) for o in boxes): break
            boxes.append(b); lay.append((pw, ph, cx, cy, ang, None, bool(rng.integers(2))))
        if len(lay) == n: break
    p = f"/tmp/stress_{t}.png"; make_scan(p, lay)
    img = cv2.imread(p); d = detect_photos(img)
    # check count and area match
    good = len(d) == len(lay)
    if good:
        exp = sorted(pw*ph*90000 for pw, ph, *_ in lay); got = sorted(x.image.shape[0]*x.image.shape[1] for x in d)
        good = all(abs(a-b)/a < 0.08 for a, b in zip(exp, got))
    ok += good
    if not good:
        fails.append(t); cv2.imwrite(f"/tmp/stress_fail_{t}.jpg", cv2.resize(draw_detections(img, d), None, fx=0.25, fy=0.25))
print(f"{ok}/{N} correct; fails: {fails}")
