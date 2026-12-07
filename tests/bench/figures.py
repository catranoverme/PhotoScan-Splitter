"""Pipeline-stage figures and benchmark charts (as used on brownbreadwine.me/projects/photoscan-splitter).

Usage (from the repo root, after tests/bench/bench.py all):
    python tests/bench/figures.py [OUT_DIR]      default: tests/bench/figures/
Needs matplotlib (pip install matplotlib).
"""
import sys, os, json
import numpy as np, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS = os.path.join(HERE, "results")
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "figures")
TMP = __import__("tempfile").gettempdir()
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(REPO, "tests"))
import detector, datestamp
from detector import detect_photos, draw_detections
from make_synthetic import make_scan, make_photo

# ---- style (site palette: dark brown surface, cream text; validated series colours)
BG, CARD, FG, MUTED, LINE = "#1f1915", "#241d18", "#ece2d0", "#a8977f", "#3b3029"
S1, S2, S3, S4 = "#338ced", "#e76624", "#00a888", "#d28e05"
plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "text.color": FG, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": LINE, "font.family": ["Inter", "DejaVu Sans"], "font.size": 13,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
})


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=110, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def panel(ax, img, title, cmap=None):
    ax.imshow(img, cmap=cmap, interpolation="lanczos")
    ax.set_title(title, color=FG, fontsize=14, loc="left", pad=8, fontweight="semibold")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)


# =========================================================== F1 detection pipeline
make_scan(os.path.join(TMP, "fig_a.png"), [
    (6, 4, 3.3, 2.4, 2.5, "'98 5 23", False),
    (4, 6, 2.3, 8.1, -3, "'03 12 7", False),
    (3.5, 2.5, 6.5, 7.0, 7, "8 14 '91", True),
])
scan = cv2.imread(os.path.join(TMP, "fig_a.png"))
H, W = scan.shape[:2]
scale = detector.WORK_SIZE / max(H, W)
small = cv2.resize(scan, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
lab = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
dist = np.linalg.norm(lab - detector._background_lab(lab), axis=2)
edges = detector._edge_map(scan, (small.shape[1], small.shape[0]))
mask = detector._foreground_mask(small, edges)
dets = detect_photos(scan)
vis = draw_detections(scan, dets)

fig, axs = plt.subplots(1, 5, figsize=(19, 6.2), gridspec_kw=dict(wspace=0.06))
panel(axs[0], rgb(small), "1 · Raw bed scan")
panel(axs[1], np.clip(dist / 40, 0, 1), "2 · Colour distance (ΔE)", "magma")
panel(axs[2], edges, "3 · Fine edges", "gray")
panel(axs[3], mask, "4 · Cleaned mask", "gray")
panel(axs[4], rgb(cv2.resize(vis, small.shape[1::-1])), "5 · Rotated boxes")
save(fig, "ps-detect-stages")

# the straightened crops
fig, axs = plt.subplots(1, len(dets), figsize=(16, 4.2), gridspec_kw=dict(width_ratios=[d.image.shape[1] / d.image.shape[0] for d in dets], wspace=0.08))
for ax, d in zip(axs, dets):
    panel(ax, rgb(d.image), f"{d.image.shape[1]}×{d.image.shape[0]} px · tilt {-(d.angle + 90 if d.angle < -45 else d.angle):+.1f}°")
save(fig, "ps-detect-crops")

# =========================================================== F2 touching prints
fig, axs = plt.subplots(1, 2, figsize=(13, 7.2), gridspec_kw=dict(wspace=0.06))
for ax, gmm, col, txt in [(axs[0], 1.5, (60, 100, 231), "1.5 mm gap: mask bridges it, one box"),
                          (axs[1], 4.0, (0, 200, 0), "4 mm gap: two prints")]:
    gi = gmm / 25.4
    make_scan(os.path.join(TMP, "fig_b.png"), [(6, 4, 3.3, 2.3, 0, None, True), (6, 4, 3.3, 2.3 + 4 + gi, 0, None, False)])
    im = cv2.imread(os.path.join(TMP, "fig_b.png")); ds = detect_photos(im)
    v = im.copy()
    for d in ds: cv2.polylines(v, [d.box.astype(np.int32)], True, col, 12)
    panel(ax, rgb(v[0:2650, 0:2000]), f"{txt} · {len(ds)} found")
save(fig, "ps-touching")

G = {float(k): v for k, v in json.load(open(os.path.join(RESULTS, "gap.json"))).items()}
gx = sorted(G)
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.plot(gx, [100 * G[k] for k in gx], color=S1, lw=2, marker="o", ms=8, mec=BG, mew=2)
ax.axvspan(3.25, 7.3, color=S3, alpha=0.08, lw=0)
ax.text(3.45, 50, "always split\n(3.5 mm and up)", color=FG, fontsize=12.5)
ax.text(0.35, 70, "close-kernel bridges the gap;\nthe seam finder rescues a few", color=MUTED, fontsize=12)
ax.set_xlabel("gap between two level 6×4 prints (mm)"); ax.set_ylabel("split correctly (%)")
ax.set_ylim(-5, 108); ax.set_xlim(0, 7.3)
ax.yaxis.grid(True, color=LINE, lw=0.8); ax.set_axisbelow(True)
save(fig, "ps-chart-gap")

# =========================================================== F3 white-edge recovery
from white_edge import scan as wscan, LAYOUT
bedw, _ = wscan(LAYOUT, 0)
orig = detector._extend_white_sides
with_ = detect_photos(bedw)
detector._extend_white_sides = lambda a, b, r, o, lid_ref=None: r
without = detect_photos(bedw)
detector._extend_white_sides = orig
def boxes(img, ds, col):
    v = img.copy()
    for d in ds: cv2.polylines(v, [d.box.astype(np.int32)], True, col, 9)
    return v
y0, y1, x0, x1 = 0, 1430, 0, 2060  # top print, sky fades to white at the top edge
fig, axs = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw=dict(wspace=0.05))
panel(axs[0], rgb(boxes(bedw, without, (60, 100, 231))[y0:y1, x0:x1]), "Colour mask only: box stops at the haze")
panel(axs[1], rgb(boxes(bedw, with_, (0, 200, 0))[y0:y1, x0:x1]), "With line-by-line edge recovery")
save(fig, "ps-white-edge")

# =========================================================== F4 date reader
ph = make_photo(1800, 1200, 21, "'98 5 23", False)
Hh, Ww = ph.shape[:2]
region = ph[int(Hh * 0.6):, int(Ww * 0.25):]
imask = datestamp._imprint_mask(region, min(Hh, Ww))
cands = datestamp._line_candidates(imask, min(Hh, Ww))
lx, ly, lw, lh, _ = cands[0]
padd = max(2, lh // 6)
line = datestamp._clean_line(imask[max(0, ly - padd):ly + lh + padd, max(0, lx - padd):lx + lw + padd].copy(), lh)
des = datestamp._deslant(line)
groups, conf = datestamp._read_line_7seg(line)
res = datestamp.read_date(ph)
reg_vis = region.copy()
cv2.rectangle(reg_vis, (lx, ly), (lx + lw, ly + lh), (0, 200, 0), 3)

fig = plt.figure(figsize=(17, 7.4))
g = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], wspace=0.08, hspace=0.3)
panel(fig.add_subplot(g[0, 0]), rgb(ph), "Print (corner checked in all 4 rotations)")
panel(fig.add_subplot(g[0, 1]), rgb(reg_vis), "Bottom-right search area")
panel(fig.add_subplot(g[0, 2]), imask, "Warm, thin, locally bright strokes", "gray")
ys, xs = np.nonzero(line)
panel(fig.add_subplot(g[1, 0]), line[ys.min():ys.max() + 1, :], "Line crop (italic)", "gray")
ys2, xs2 = np.nonzero(des)
panel(fig.add_subplot(g[1, 1]), des[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1], "De-slanted: shear with most empty columns", "gray")
ax = fig.add_subplot(g[1, 2]); ax.axis("off")
ax.text(0.0, 0.78, "Decoded", color=MUTED, fontsize=14, transform=ax.transAxes)
ax.text(0.0, 0.45, " ".join(groups), color="#ff8a2a", fontsize=44, fontweight="bold", family="DejaVu Sans Mono", transform=ax.transAxes)
ax.text(0.0, 0.12, f"→ {res.date:%d %B %Y}   ·   confidence {res.confidence:.2f}", color=FG, fontsize=16, transform=ax.transAxes)
save(fig, "ps-date-stages")

# 7-segment decoding diagram for one digit
fig, axs = plt.subplots(1, 2, figsize=(10, 5.2), gridspec_kw=dict(width_ratios=[1, 1.4], wspace=0.15))
# find a '9' or '8' glyph: use the widest non-1 run in the deslanted line
d2 = des[ys2.min():ys2.max() + 1, xs2.min():xs2.max() + 1]
colhas = (d2 > 0).sum(0) > 0
runs, s = [], None
for i, cc in enumerate(list(colhas) + [False]):
    if cc and s is None: s = i
    elif not cc and s is not None: runs.append((s, i)); s = None
big = [r for r in runs if r[1] - r[0] > d2.shape[0] * 0.42]
def _pat(rr):
    c_ = d2[:, rr[0]:rr[1]]; y_ = np.nonzero(c_.sum(1))[0]; c_ = c_[y_.min():y_.max() + 1]
    return datestamp._decode_digit(c_)[0]
r0, r1 = next((r for r in big if _pat(r) == "5"), big[0])
cell = d2[:, r0:r1]; yy = np.nonzero(cell.sum(1))[0]; cell = cell[yy.min():yy.max() + 1]
dd = cv2.resize(cell, (200, 360), interpolation=cv2.INTER_AREA)
axs[0].imshow(dd, cmap="gray"); axs[0].set_xticks([]); axs[0].set_yticks([])
for sp in axs[0].spines.values(): sp.set_visible(False)
zones = dict(a=(0, .16, .25, .75), b=(.12, .45, .68, 1), c=(.55, .88, .68, 1), d=(.84, 1, .25, .75),
             e=(.55, .88, 0, .32), f=(.12, .45, 0, .32), g=(.42, .58, .25, .75))
d01 = cv2.resize(cell, (20, 36), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
vals = {k: float(d01[int(a * 36):int(b * 36), int(c0 * 20):int(c1 * 20)].mean()) for k, (a, b, c0, c1) in zones.items()}
thr = max(0.18, 0.45 * max(vals.values()))
for k, (a, b, c0, c1) in zones.items():
    on = vals[k] > thr
    axs[0].add_patch(plt.Rectangle((c0 * 200, a * 360), (c1 - c0) * 200, (b - a) * 360, fill=False,
                                   ec=S3 if on else S2, lw=2.2, ls="-" if on else "--"))
    axs[0].text((c0 + c1) / 2 * 200, (a + b) / 2 * 360, k, color=FG, ha="center", va="center", fontsize=15, fontweight="bold")
axs[0].set_title("7 sampling zones on one digit", color=FG, loc="left", fontsize=14, fontweight="semibold")
order = list("abcdefg")
axs[1].barh(order[::-1], [vals[k] for k in order[::-1]], color=[S3 if vals[k] > thr else S2 for k in order[::-1]], height=0.6)
axs[1].axvline(thr, color=FG, lw=1.2, ls=":")
axs[1].text(thr + 0.01, 6.45, f"threshold {thr:.2f}", color=FG, fontsize=12)
pat = "".join(str(int(vals[k] > thr)) for k in order)
axs[1].set_title(f"Ink per zone → pattern {pat} → “{datestamp.SEG_DIGITS.get(tuple(int(c) for c in pat), '?')}”", color=FG, loc="left", fontsize=14, fontweight="semibold")
axs[1].set_xlabel("share of zone covered by stroke pixels")
axs[1].set_xlim(0, 1)
save(fig, "ps-7seg")

# =========================================================== charts
D = json.load(open(os.path.join(RESULTS, "date.json")))

def outcome(rows):
    n = len(rows)
    written_ok = sum(r["conf"] >= .5 and r["correct"] for r in rows)
    written_bad = sum(r["conf"] >= .5 and not r["correct"] for r in rows)
    flagged = sum(r["found"] and r["conf"] < .5 for r in rows)
    missing = sum(not r["found"] for r in rows)
    return [written_ok / n * 100, flagged / n * 100, missing / n * 100, written_bad / n * 100]

labels = ["Written, correct", "Flagged CHECK_ for review", "No imprint found", "Written, wrong"]
cols = [S1, S2, S3, S4]
fig, ax = plt.subplots(figsize=(13, 3.6))
for yi, (mode, name) in enumerate([("known", "Imprint style set"), ("auto", "Auto-detect")]):
    left = 0
    for v, c, lab in zip(outcome(D[mode]), cols, labels):
        ax.barh(yi, v, left=left, color=c, height=0.56, edgecolor=BG, linewidth=2, label=lab if yi == 0 else None)
        if v >= 4:
            ax.text(left + v / 2, yi, f"{v:.0f}%", ha="center", va="center", color="#ffffff", fontsize=13, fontweight="bold")
        left += v
ax.set_yticks([0, 1]); ax.set_yticklabels(["Imprint style set", "Auto-detect"], color=FG, fontsize=14)
ax.set_xlim(0, 100); ax.set_xlabel("share of 200 synthetic prints (%)")
ax.tick_params(axis="y", length=0)
ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, fontsize=12.5, handlelength=1, labelcolor=FG)
save(fig, "ps-chart-dates")

# digits read correctly by print size and dpi
sizes = ["3.5x2.5", "5x3.5", "6x4"]
fig, ax = plt.subplots(figsize=(9.5, 4.6))
xw = np.arange(3)
for k, (dpi, c) in enumerate([(300, S1), (600, S2)]):
    vals_ = []
    for s in sizes:
        rr = [r for r in D["known"] if r["size"] == s and r["dpi"] == dpi]
        vals_.append(100 * sum(r["correct"] for r in rr) / len(rr))
    bars = ax.bar(xw + (k - .5) * 0.36, vals_, width=0.34, color=c, edgecolor=BG, linewidth=2, label=f"{dpi} dpi")
    for b, v in zip(bars, vals_):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", color=FG, fontsize=12.5)
ax.set_xticks(xw); ax.set_xticklabels(['3.5×2.5"', '5×3.5"', '6×4"'], color=FG)
ax.set_ylim(0, 105); ax.set_ylabel("dates read correctly (%)")
ax.yaxis.grid(True, color=LINE, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right", labelcolor=FG)
save(fig, "ps-chart-size")

# white-edge recovery
Wd = json.load(open(os.path.join(RESULTS, "white.json")))
fig, ax = plt.subplots(figsize=(9.5, 4.6))
sh = [r["shadow"] for r in Wd["with"]]
for k, (key, c, lab) in enumerate([("without", S2, "Colour mask only"), ("with", S1, "With edge recovery")]):
    lo = [100 * min(r["ratios"]) for r in Wd[key]]
    bars = ax.bar(np.arange(4) + (k - .5) * 0.36, lo, width=0.34, color=c, edgecolor=BG, linewidth=2, label=lab)
    for b, v in zip(bars, lo):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.0f}%", ha="center", color=FG, fontsize=12.5)
ax.set_xticks(range(4)); ax.set_xticklabels(["none", "faint (4)", "light (10)", "clear (25)"], color=FG)
ax.set_xlabel("darkness of the shadow line at the paper edge")
ax.set_ylim(0, 108); ax.set_ylabel("worst print: area found (%)")
ax.yaxis.grid(True, color=LINE, lw=0.8); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, labelcolor=FG)
save(fig, "ps-chart-white")

# timing
T = json.load(open(os.path.join(RESULTS, "timing.json")))["runs"]
fig, ax = plt.subplots(figsize=(11, 3.3))
for yi, dpi in enumerate([600, 300]):
    rr = [r for r in T if r["dpi"] == dpi]
    parts = [np.median([r[k] for r in rr]) for k in ("detect", "date", "save")]
    left = 0
    for v, c, lab in zip(parts, [S1, S2, S3], ["Find & straighten", "Read dates", "Write JPEG + EXIF"]):
        ax.barh(yi, v, left=left, color=c, height=0.56, edgecolor=BG, linewidth=2, label=lab if yi == 0 else None)
        if v > 0.25: ax.text(left + v / 2, yi, f"{v:.1f}s", ha="center", va="center", color="#fff", fontsize=12.5, fontweight="bold")
        left += v
    ax.text(left + 0.05, yi, f"{left:.1f}s total", va="center", color=FG, fontsize=13)
ax.set_yticks([0, 1]); ax.set_yticklabels(['600 dpi\n36 MP bed', '300 dpi\n9 MP bed'], color=FG)
ax.tick_params(axis="y", length=0)
ax.set_xlim(0, 3); ax.set_xlabel("seconds per 3-print scan, after the scanner finishes (median of 3, 2-core cloud VM)")
ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.02), frameon=False, labelcolor=FG)
save(fig, "ps-chart-timing")
print("figures done")
