"""
Find individual photos on a flatbed scan and return each one cropped and straightened.

Works on a full-bed scan (white scanner lid as background) with any number of
prints laid on it at slight angles. Strategy:
  1. Work on a downscaled copy for speed.
  2. Estimate the background colour from the outer border of the bed.
  3. Foreground = pixels that differ from the background colour, OR strong edges
     (edges matter for prints with white borders on a white lid).
  4. Close gaps, fill holes, open to cut thin bridges between nearby prints.
  5. Each large blob -> minimum-area rotated rectangle -> perspective warp on the
     full-resolution image.
  6. Blobs that look like two prints touching are split with a watershed.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WORK_SIZE = 1200  # long side of the working copy, in pixels


@dataclass
class DetectedPhoto:
    image: np.ndarray          # cropped, straightened BGR image (full resolution)
    box: np.ndarray            # 4x2 corner points in the original scan's coordinates
    angle: float               # rotation that was corrected, degrees


def _background_lab(lab: np.ndarray) -> np.ndarray:
    h, w = lab.shape[:2]
    b = max(4, int(min(h, w) * 0.02))
    border = np.concatenate([
        lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
        lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3),
    ])
    # Only trust the brightest border pixels: a print may touch the bed edge.
    L = border[:, 0]
    bright = border[L >= np.percentile(L, 50)]
    return np.median(bright, axis=0)


def _edge_map(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Edges found at ~2x working resolution, then max-pooled down so thin paper-edge
    shadows (the only cue for white-bordered prints on a white lid) survive."""
    H, W = img.shape[:2]
    s2 = min(1.0, 2 * size[0] / W)
    mid = cv2.resize(img, (int(W * s2), int(H * s2)), interpolation=cv2.INTER_AREA)
    gray = cv2.GaussianBlur(cv2.cvtColor(mid, cv2.COLOR_BGR2GRAY), (3, 3), 0)
    e = cv2.Canny(gray, 12, 36)
    e = cv2.dilate(e, np.ones((3, 3), np.uint8))
    e = cv2.resize(e, size, interpolation=cv2.INTER_AREA)
    return (e > 40).astype(np.uint8) * 255


def _foreground_mask(small: np.ndarray, edges: np.ndarray | None = None) -> np.ndarray:
    h, w = small.shape[:2]
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg = _background_lab(lab)
    dist = np.linalg.norm(lab - bg, axis=2)
    colour_mask = (dist > 14).astype(np.uint8) * 255

    if edges is None:
        gray = cv2.cvtColor(blur, cv2.COLOR_BGR2GRAY)
        edges = cv2.dilate(cv2.Canny(gray, 20, 60), np.ones((3, 3), np.uint8))

    mask = cv2.bitwise_or(colour_mask, edges)

    # Ignore the very edge of the bed (scanner glass frame shadows, lid gaps).
    m = max(2, int(min(h, w) * 0.006))
    mask[:m] = 0; mask[-m:] = 0; mask[:, :m] = 0; mask[:, -m:] = 0

    k = max(3, int(min(h, w) * 0.012)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))

    # Fill holes (the inside of white-bordered / light prints).
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, cnts, -1, 255, cv2.FILLED)

    # Opening removes dust, scratches and thin bridges between close prints.
    k2 = max(3, int(min(h, w) * 0.015)) | 1
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k2, k2)))
    return filled


def _solidity(mask: np.ndarray) -> float:
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    c = max(cnts, key=cv2.contourArea)
    r = cv2.minAreaRect(c)
    ra = r[1][0] * r[1][1]
    return cv2.contourArea(c) / ra if ra else 0.0


def _pieces(mask: np.ndarray, min_area: float) -> list[np.ndarray]:
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=4)
    return [((lab == i) * 255).astype(np.uint8) for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_area]


def _cut_at_corners(blob: np.ndarray, min_area: float, depth: int = 0) -> list[np.ndarray]:
    """Split a union of touching rectangles by cutting from its inward (concave) corners."""
    sol = _solidity(blob)
    if sol > 0.93 or depth > 4:
        return [blob]
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c, returnPoints=False)
    try:
        defects = cv2.convexityDefects(c, hull)
    except cv2.error:
        defects = None
    if defects is None:
        return [blob]
    diag = np.hypot(*blob.shape)
    defects = np.asarray(defects).reshape(-1, 4)
    pts_idx = [int(d[2]) for d in defects if d[3] / 256.0 > diag * 0.01]
    if not pts_idx:
        return [blob]
    pts = c[:, 0, :].astype(np.float32)
    N = len(pts)
    k = max(5, N // 60)

    cuts = []
    for i in pts_idx:
        P = pts[i]
        for j in (i - k, i + k):
            d = P - pts[j % N]   # direction of the edge arriving at the corner -> continue it
            nd = np.linalg.norm(d)
            if nd > 0:
                cuts.append((P, P + d / nd * diag))
    for a in range(len(pts_idx)):
        for b in range(a + 1, len(pts_idx)):
            cuts.append((pts[pts_idx[a]], pts[pts_idx[b]]))

    best, best_score = None, sol
    for p0, p1 in cuts:
        m = blob.copy()
        cv2.line(m, tuple(int(v) for v in p0), tuple(int(v) for v in p1), 0, 3)
        parts = _pieces(m, min_area)
        if len(parts) < 2:
            continue
        lost = 1 - sum(cv2.countNonZero(p) for p in parts) / cv2.countNonZero(blob)
        if lost > 0.05:
            continue
        score = min(_solidity(p) for p in parts)
        if score > best_score + 0.03:
            best, best_score = parts, score
    if best is None:
        return [blob]
    return [q for p in best for q in _cut_at_corners(p, min_area, depth + 1)]


def _merge_rectangular(parts: list[np.ndarray]) -> list[np.ndarray]:
    """Undo over-cutting: re-join neighbouring pieces whose union is a clean rectangle."""
    k = np.ones((7, 7), np.uint8)
    changed = True
    while changed and len(parts) > 1:
        changed = False
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                u = cv2.bitwise_or(parts[i], parts[j])
                u = cv2.morphologyEx(u, cv2.MORPH_CLOSE, k)
                if len(_pieces(u, 1)) == 1 and _solidity(u) > 0.96:
                    parts = [p for n, p in enumerate(parts) if n not in (i, j)] + [u]
                    changed = True
                    break
            if changed:
                break
    return parts


def _split_touching(blob: np.ndarray, min_area: float) -> list[np.ndarray]:
    """Try to split a blob that is really several prints touching each other."""
    parts = _merge_rectangular(_cut_at_corners(blob, min_area))
    if len(parts) >= 2:
        return parts
    dist = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    best = None
    for frac in (0.35, 0.45, 0.55, 0.65):
        _, seeds = cv2.threshold(dist, frac * dist.max(), 255, cv2.THRESH_BINARY)
        seeds = seeds.astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(seeds)
        big = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > min_area * 0.05]
        if len(big) >= 2:
            best = (labels, big)
            break
    if best is None:
        return [blob]
    labels, big = best
    markers = np.zeros(blob.shape, np.int32)
    for j, i in enumerate(big, start=1):
        markers[labels == i] = j + 1
    markers[blob == 0] = 1
    ws = cv2.watershed(cv2.cvtColor(blob, cv2.COLOR_GRAY2BGR), markers)
    parts = []
    for j in range(2, len(big) + 2):
        p = ((ws == j) & (blob > 0)).astype(np.uint8) * 255
        if cv2.countNonZero(p) >= min_area:
            parts.append(p)
    return parts if len(parts) >= 2 else [blob]


def _rect_warp_matrix(rect):
    box = _order_corners(cv2.boxPoints(rect).astype(np.float32))
    tl, tr, br, bl = box
    W = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    H = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    return cv2.getPerspectiveTransform(box, dst), W, H


def _find_seam(gray: np.ndarray, axis: int) -> int | None:
    """Find a thin straight line running across the whole crop (where two prints meet).
    axis=0 -> horizontal seam (returns row), axis=1 -> vertical seam (returns column)."""
    g = gray if axis == 0 else gray.T
    n = g.shape[0]
    if n < 40:
        return None
    g = g.astype(np.float32)
    off = 3
    # "Line-ness": row differs from rows a few px above AND below in the same direction.
    up, mid, dn = g[:-2 * off], g[off:-off], g[2 * off:]
    line = np.minimum(np.abs(mid - up), np.abs(mid - dn)) * (np.sign(mid - up) == np.sign(mid - dn))
    frac = (line > 10).mean(axis=1)
    frac = np.convolve(frac, np.ones(3) / 3, mode="same")
    lo, hi = int(n * 0.15), int(n * 0.85)
    if hi - lo <= 2 * off:
        return None
    seg = frac[lo - off:hi - off]
    i = int(np.argmax(seg))
    if seg[i] < 0.6:
        return None
    return i + lo


def _split_by_seams(small: np.ndarray, rect, min_area: float, depth: int = 0) -> list:
    """Recursively split a rotated rect wherever a seam between two prints is visible."""
    if depth > 3:
        return [rect]
    M, W, H = _rect_warp_matrix(rect)
    if W < 30 or H < 30:
        return [rect]
    crop = cv2.warpPerspective(small, M, (W, H))
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    inv = np.linalg.inv(M)
    for axis in (0, 1):
        s = _find_seam(gray, axis)
        if s is None:
            continue
        if axis == 0:
            pieces = [(0, 0, W, s), (0, s, W, H)]
        else:
            pieces = [(0, 0, s, H), (s, 0, W, H)]
        out = []
        for x0, y0, x1, y1 in pieces:
            if (x1 - x0) * (y1 - y0) < min_area:
                out = []
                break
            pts = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]).reshape(-1, 1, 2)
            back = cv2.perspectiveTransform(pts, inv).reshape(-1, 2)
            out.append(cv2.minAreaRect(back))
        if out:
            return [r for o in out for r in _split_by_seams(small, o, min_area, depth + 1)]
    return [rect]


def _order_corners(pts: np.ndarray) -> np.ndarray:
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _warp(img: np.ndarray, rect, scale: float, inset: float) -> tuple[np.ndarray, np.ndarray]:
    (cx, cy), (rw, rh), ang = rect
    rect_full = ((cx / scale, cy / scale), (max(1, rw / scale - 2 * inset), max(1, rh / scale - 2 * inset)), ang)
    box = _order_corners(cv2.boxPoints(rect_full).astype(np.float32))
    tl, tr, br, bl = box
    W = int(round(max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))))
    H = int(round(max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))))
    dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
    M = cv2.getPerspectiveTransform(box, dst)
    out = cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return out, box


def detect_photos(img: np.ndarray, min_area_frac: float = 0.012, inset_frac: float = 0.004) -> list[DetectedPhoto]:
    """Return every photo found on the scan, in reading order (top-to-bottom, left-to-right)."""
    H, W = img.shape[:2]
    scale = WORK_SIZE / max(H, W)
    small = cv2.resize(img, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA)
    sh, sw = small.shape[:2]
    mask = _foreground_mask(small, _edge_map(img, (small.shape[1], small.shape[0])))

    min_area = sh * sw * min_area_frac
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    blobs = []
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        rect = cv2.minAreaRect(c)
        rect_area = rect[1][0] * rect[1][1]
        solidity = area / rect_area if rect_area else 0
        if solidity < 0.93:  # not rectangular -> probably prints touching
            blob = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(blob, [c], -1, 255, cv2.FILLED)
            for part in _split_touching(blob, min_area):
                pc, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if pc:
                    pcm = max(pc, key=cv2.contourArea)
                    if cv2.contourArea(pcm) >= min_area:
                        blobs.append(pcm)
        else:
            blobs.append(c)

    rects = []
    for c in blobs:
        rects += _split_by_seams(small, cv2.minAreaRect(c), min_area)

    inset = max(H, W) * inset_frac
    results = []
    for rect in rects:
        crop, box = _warp(img, rect, scale, inset)
        if crop.shape[0] < 20 or crop.shape[1] < 20:
            continue
        angle = rect[2] if rect[2] < 45 else rect[2] - 90
        results.append(DetectedPhoto(crop, box, float(angle)))

    # Reading order: group into rows by vertical centre, then left-to-right.
    if results:
        heights = [np.ptp(r.box[:, 1]) for r in results]
        row_tol = np.median(heights) * 0.5
        results.sort(key=lambda r: r.box[:, 1].mean())
        rows, cur = [], [results[0]]
        for r in results[1:]:
            if abs(r.box[:, 1].mean() - np.mean([x.box[:, 1].mean() for x in cur])) < row_tol:
                cur.append(r)
            else:
                rows.append(cur); cur = [r]
        rows.append(cur)
        results = [r for row in rows for r in sorted(row, key=lambda x: x.box[:, 0].mean())]
    return results


def draw_detections(img: np.ndarray, photos: list[DetectedPhoto]) -> np.ndarray:
    vis = img.copy()
    t = max(3, int(max(img.shape[:2]) / 400))
    for i, p in enumerate(photos, 1):
        cv2.polylines(vis, [p.box.astype(np.int32)], True, (0, 200, 0), t)
        x, y = p.box[0].astype(int)
        cv2.putText(vis, str(i), (x + 3 * t, y + 12 * t), cv2.FONT_HERSHEY_SIMPLEX, t / 2.5, (0, 0, 255), t)
    return vis
