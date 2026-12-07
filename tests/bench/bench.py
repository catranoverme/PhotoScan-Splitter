"""Benchmarks for PhotoScan Splitter, built on the synthetic scan generator in tests/.

Usage (from the repo root):
    python tests/bench/bench.py PART        PART = date | detect | white | timing | gap | all
Results are written to tests/bench/results/PART.json; draw charts with tests/bench/figures.py.
"""
import sys, os, json, time, tempfile, datetime as dt
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(HERE, "results")
TMP = tempfile.gettempdir()
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "tests"))
from make_synthetic import make_photo, make_scan
from datestamp import read_date
import detector
from detector import detect_photos


def run(part):
  res = {}

  if part == "date":
      N = 200
      for mode in ("auto", "known"):
          rng = np.random.default_rng(42)
          rows = []
          for t in range(N):
              d = dt.date(1975, 1, 1) + dt.timedelta(days=int(rng.integers(0, 365 * 30)))
              fmt = int(rng.integers(3)); yy = f"{d.year % 100:02d}"
              stamp = [f"'{yy} {d.month} {d.day}", f"{d.month} {d.day} '{yy}", f"{d.day} {d.month} '{yy}"][fmt]
              dpi = [300, 600][rng.integers(2)]; size = int(rng.integers(3))
              pw, ph = [(6, 4), (5, 3.5), (3.5, 2.5)][size]
              seed = int(rng.integers(1000)); wb = bool(rng.integers(2)); k = int(rng.integers(4))
              img = np.ascontiguousarray(np.rot90(make_photo(int(pw * dpi), int(ph * dpi), seed, stamp, wb), k))
              t0 = time.perf_counter()
              r = read_date(img, ["YMD", "MDY", "DMY"][fmt] if mode == "known" else "auto")
              ms = (time.perf_counter() - t0) * 1000
              # digits read correctly regardless of order?
              digits_ok = r is not None and sorted(r.text.replace("'", "").split()) == sorted(stamp.replace("'", "").split())
              rows.append(dict(fmt=["YMD", "MDY", "DMY"][fmt], dpi=dpi, size=f"{pw}x{ph}", wb=wb,
                               found=r is not None, digits_ok=bool(digits_ok),
                               correct=bool(r is not None and r.date == d),
                               conf=(r.confidence if r else 0.0), ms=ms,
                               ambiguous=(d.day <= 12 and fmt != 0)))
          res[mode] = rows

  elif part == "detect":
      sizes = [(6, 4), (4, 6), (5, 3.5), (3.5, 5), (3.5, 2.5), (4, 4)]
      rows = []
      for seed in (0, 1, 2):
          rng = np.random.default_rng(seed)
          for t in range(30):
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
              p = os.path.join(TMP, "bench_det.png"); make_scan(p, lay)
              img = cv2.imread(p)
              t0 = time.perf_counter(); d = detect_photos(img); ms = (time.perf_counter() - t0) * 1000
              # match each true print to nearest detection centre
              per = []
              for (pw, ph, cx, cy, ang, _, wb) in lay:
                  c = np.array([cx * 300, cy * 300])
                  if not d: break
                  j = int(np.argmin([np.linalg.norm(x.box.mean(axis=0) - c) for x in d]))
                  x = d[j]
                  area = x.image.shape[0] * x.image.shape[1] / (pw * ph * 90000)
                  # angle error: detector angle vs placed angle (cv2 rotates CCW for +ang)
                  a = -x.angle
                  err = min(abs(((a - ang) + 45) % 90 - 45), 90)
                  per.append(dict(area=area, angle_err=float(err), tilt=float(ang), wb=wb,
                                  centre_err_px=float(np.linalg.norm(x.box.mean(axis=0) - c))))
              rows.append(dict(n=len(lay), found=len(d), ms=ms, prints=per,
                               min_gap=None))
      res["layouts"] = rows

  elif part == "white":
      from white_edge import scan, LAYOUT
      orig = detector._extend_white_sides
      out = {}
      for label, fn in (("with", orig), ("without", lambda mid_lab, mid_hp, rect, others, lid_ref=None: rect)):
          detector._extend_white_sides = fn
          rows = []
          for shadow in (0, 4, 10, 25):
              bed, truth = scan(LAYOUT, shadow)
              d = detect_photos(bed)
              got = sorted(x.image.shape[0] * x.image.shape[1] for x in d)
              rows.append(dict(shadow=shadow, found=len(d),
                               ratios=[g / t for g, t in zip(got, sorted(truth))] if len(got) == len(truth) else []))
          out[label] = rows
      detector._extend_white_sides = orig
      res = out

  elif part == "timing":
      import pipeline
      rows = []
      for dpi in (300, 600):
          for rep in range(3):
              W, H = int(8.5 * dpi), int(11.7 * dpi)
              lay = [(6, 4, 3.3, 2.4, 2.5, "'98 5 23", False), (4, 6, 2.3, 8.1, -3, "'03 12 7", False),
                     (3.5, 2.5, 6.5, 7.0, 7, "8 14 '91", True)]
              make_scan(os.path.join(TMP, "bench_t.png"), lay, dpi=dpi)
              img = cv2.imread(os.path.join(TMP, "bench_t.png"))
              t0 = time.perf_counter(); d = detect_photos(img); t1 = time.perf_counter()
              dates = [read_date(x.image) for x in d]; t2 = time.perf_counter()
              for i, x in enumerate(d):
                  ex = pipeline._exif_bytes(dates[i].date if dates[i] else None, "bench")
                  pipeline._write_jpeg(os.path.join(TMP, f"bench_out_{i}.jpg"), x.image, 95, ex, dpi)
              t3 = time.perf_counter()
              rows.append(dict(dpi=dpi, detect=t1 - t0, date=t2 - t1, save=t3 - t2, mp=W * H / 1e6,
                               dates=[str(x.date) if x else None for x in dates]))
      res["runs"] = rows

  elif part == "gap":
      # How close can two level 6x4 prints sit before they merge?
      for g in [0.25, 0.5, 1, 1.5, 2, 3, 3.5, 4, 4.5, 5, 7]:
          ok, N = 0, 6
          wrng = np.random.default_rng(3)
          for t in range(N):
              wb1, wb2 = bool(wrng.integers(2)), bool(wrng.integers(2))
              lay = [(6, 4, 3.3, 2.3, 0.0, None, wb1), (6, 4, 3.3, 2.3 + 4 + g / 25.4, 0.0, None, wb2)]
              p = os.path.join(TMP, "bench_gap.png"); make_scan(p, lay)
              d = detect_photos(cv2.imread(p))
              ok += len(d) == 2 and all(abs(x.image.shape[0] * x.image.shape[1] / (24 * 90000) - 0.965) < 0.04 for x in d)
          res[g] = ok / N
          print(f"  gap {g} mm: {ok}/{N}", flush=True)

  os.makedirs(RESULTS, exist_ok=True)
  json.dump(res, open(os.path.join(RESULTS, f"{part}.json"), "w"), indent=1, default=str)
  print("done", part, flush=True)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["all"]
    if parts == ["all"]:
        parts = ["detect", "date", "white", "timing", "gap"]
    for p in parts:
        run(p)
