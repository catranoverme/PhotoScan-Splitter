"""
Read the orange/red date imprint that film cameras burned into the corner of a photo
(e.g.  '98 5 23   or   5 23 '98   or   23 5 '98).

Pipeline:
  * For each of the 4 orientations, look in the bottom-right area for a horizontal
    line of bright orange/red marks (the imprint).
  * De-slant it (imprint fonts are often italic), cut it into digits by column gaps,
    and decode each digit with a 7-segment reader.
  * Optional fallback to Tesseract if it is installed.
  * Parse the digit groups into a plausible date.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

import cv2
import numpy as np

# 7-segment patterns, order: a b c d e f g
SEG_DIGITS = {
    (1, 1, 1, 1, 1, 1, 0): "0", (0, 1, 1, 0, 0, 0, 0): "1", (1, 1, 0, 1, 1, 0, 1): "2",
    (1, 1, 1, 1, 0, 0, 1): "3", (0, 1, 1, 0, 0, 1, 1): "4", (1, 0, 1, 1, 0, 1, 1): "5",
    (1, 0, 1, 1, 1, 1, 1): "6", (1, 1, 1, 0, 0, 0, 0): "7", (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9", (0, 0, 1, 1, 1, 1, 1): "6", (1, 1, 1, 0, 0, 1, 0): "7",
    (1, 1, 1, 0, 0, 1, 1): "9",
}


@dataclass
class DateResult:
    date: dt.date
    text: str          # what was read, e.g. "'98 5 23"
    confidence: float  # 0..1
    method: str        # "7seg" or "tesseract"
    rot90: int = 0     # np.rot90(photo, rot90) puts the imprint at the bottom-right


def _imprint_mask(bgr: np.ndarray, short_side: int) -> np.ndarray:
    """Thin warm strokes that are brighter than their surroundings.

    The imprint is extra light exposed onto the film, mostly in red+green, so it
    shows up as thin strokes that are locally brighter in (R+G) and warm in hue,
    whatever the photo behind it looks like (sky, a red shirt, a dark room).
    """
    b, g, r = [bgr[..., i].astype(np.float32) for i in range(3)]
    rg = ((r + g) / 2).astype(np.uint8)
    k = max(7, int(short_side * 0.015)) | 1
    tophat = cv2.morphologyEx(rg, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    warm = (r >= g) & (r - b >= 60) & (r >= 150)
    m = ((tophat > 28) & warm).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # Keep only horizontal / near-vertical strokes: 7-segment imprints are made of them,
    # while edges of objects in the photo are usually curved or diagonal.
    L = max(4, int(short_side * 0.009))
    hz = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (L, 1)))
    vt = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, L)))
    return cv2.bitwise_or(hz, vt)


def _line_candidates(mask: np.ndarray, short_side: int):
    """Find horizontal clusters of marks that could be a line of digits."""
    min_h = max(6, short_side * 0.015)
    max_h = short_side * 0.12
    # Join the separate segments of one digit (top/bottom halves) with a vertical close.
    kv = max(3, int(short_side * 0.012))
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (3, kv)))
    n, _, st, _ = cv2.connectedComponentsWithStats(joined)
    glyphs = [tuple(int(v) for v in st[i][:4]) for i in range(1, n)
              if min_h <= st[i, cv2.CC_STAT_HEIGHT] <= max_h and st[i, cv2.CC_STAT_WIDTH] <= st[i, cv2.CC_STAT_HEIGHT] * 2.6]
    if len(glyphs) < 3:
        return []
    glyphs.sort(key=lambda g: g[0])

    # Chain glyphs of similar height on the same baseline with small gaps.
    chains, used = [], set()
    for i, g in enumerate(glyphs):
        if i in used:
            continue
        chain = [g]; used.add(i)
        for j in range(i + 1, len(glyphs)):
            if j in used:
                continue
            last = chain[-1]
            h = np.median([c[3] for c in chain])
            q = glyphs[j]
            gap = q[0] - (last[0] + last[2])
            if gap > 2.0 * h:
                break
            same_line = abs((q[1] + q[3] / 2) - (last[1] + last[3] / 2)) < 0.35 * h
            if same_line and 0.65 < q[3] / h < 1.5 and gap > -0.2 * h:
                chain.append(q); used.add(j)
        if len(chain) >= 3:
            chains.append(chain)

    out = []
    for chain in chains:
        h = int(np.median([c[3] for c in chain]))
        x0 = max(0, min(c[0] for c in chain) - int(1.2 * h))   # room for a leading apostrophe
        x1 = max(c[0] + c[2] for c in chain)
        y0 = min(c[1] for c in chain); y1 = max(c[1] + c[3] for c in chain)
        x1 = min(mask.shape[1], x1 + int(1.2 * h))              # or a trailing  'YY
        out.append((x0, y0, x1 - x0, y1 - y0, len(chain)))
    out.sort(key=lambda t: -t[4])
    return out[:3]


def _clean_line(line: np.ndarray, h: int) -> np.ndarray:
    """Drop blobs in the line crop that are too big to be part of the imprint."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(line)
    Hh, Ww = line.shape
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        touches = x == 0 or y == 0 or x + w >= Ww or y + hh >= Hh
        if hh > 1.4 * h or w > 1.6 * h or (touches and hh > 0.3 * h):
            line[lab == i] = 0
    return line


def _deslant(line: np.ndarray) -> np.ndarray:
    """Pick the shear that gives the most empty columns (digits stand up straight)."""
    h, w = line.shape
    best, best_score = line, -1
    for sh in np.linspace(-0.35, 0.35, 15):
        M = np.float32([[1, sh, -sh * h / 2], [0, 1, 0]])
        out = cv2.warpAffine(line, M, (w, h), flags=cv2.INTER_NEAREST)
        cols = (out > 0).sum(axis=0)
        score = int((cols == 0).sum())
        if score > best_score:
            best, best_score = out, score
    return best


def _decode_digit(cell: np.ndarray) -> tuple[str, float]:
    h, w = cell.shape
    if w < 0.42 * h:
        return "1", 0.9
    d = cv2.resize(cell, (20, 36), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

    def frac(y0, y1, x0, x1):
        return float(d[int(y0 * 36):int(y1 * 36), int(x0 * 20):int(x1 * 20)].mean())

    vals = [
        frac(0.00, 0.16, 0.25, 0.75),  # a
        frac(0.12, 0.45, 0.68, 1.00),  # b
        frac(0.55, 0.88, 0.68, 1.00),  # c
        frac(0.84, 1.00, 0.25, 0.75),  # d
        frac(0.55, 0.88, 0.00, 0.32),  # e
        frac(0.12, 0.45, 0.00, 0.32),  # f
        frac(0.42, 0.58, 0.25, 0.75),  # g
    ]
    thr = max(0.18, 0.45 * max(vals))
    pat = tuple(int(v > thr) for v in vals)
    if pat in SEG_DIGITS:
        margin = min(abs(v - thr) for v in vals) / max(vals)
        return SEG_DIGITS[pat], min(1.0, 0.6 + margin)
    best, bd = "?", 9
    for p, ch in SEG_DIGITS.items():
        dd = sum(a != b for a, b in zip(p, pat))
        if dd < bd:
            best, bd = ch, dd
    return (best, 0.4) if bd == 1 else ("?", 0.0)


def _read_line_7seg(line: np.ndarray) -> tuple[list[str], float]:
    """Return digit groups (e.g. ["'98", "5", "23"]) and a confidence."""
    line = _deslant(line)
    ys, xs = np.nonzero(line)
    if len(xs) == 0:
        return [], 0.0
    line = line[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    H = line.shape[0]
    # Pull out apostrophes (small marks in the upper part) so they don't merge into digits.
    apostrophes, cand = [], []
    n, lab, st, _ = cv2.connectedComponentsWithStats(line)
    line = line.copy()
    for i in range(1, n):
        x, y, w, hh, a = st[i]
        if 0.12 * H < hh < 0.42 * H and y + hh <= 0.62 * H and w < 0.4 * H:
            cand.append((i, x, x + w))
            line[lab == i] = 0
    occupied = (line > 0).sum(axis=0) > 0
    m = max(1, int(0.06 * H))
    for i, x0, x1 in cand:
        if occupied[max(0, x0 - m):x1 + m].any():
            line[lab == i] = 255          # it's a broken piece of a digit, put it back
        else:
            apostrophes.append((x0, x1))
    if len(apostrophes) > 1:              # a date has at most one apostrophe
        apostrophes = apostrophes[:0]
    cols = (line > 0).sum(axis=0) > 0
    # Runs of non-empty columns = glyphs.
    runs, start = [], None
    for x, c in enumerate(list(cols) + [False]):
        if c and start is None:
            start = x
        elif not c and start is not None:
            runs.append((start, x)); start = None
    # Merge tiny gaps inside a glyph (blurry segment breaks).
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= max(1, H * 0.04):
            merged[-1] = (merged[-1][0], r[1])
        else:
            merged.append(r)

    split = []
    for x0, x1 in merged:
        w = x1 - x0
        n = max(2, int(round(w / (0.68 * H))))
        if w > 0.82 * H:
            colsum = (line[:, x0:x1] > 0).sum(axis=0)
            cuts = [x0]
            for k in range(1, n):
                c = int(k * w / n); r = max(1, int(w / n * 0.6))
                cuts.append(x0 + c - r + int(np.argmin(colsum[c - r:c + r])))
            cuts.append(x1)
            split += list(zip(cuts[:-1], cuts[1:]))
        else:
            split.append((x0, x1))

    glyphs, confs = [], []
    for x0, x1 in split:
        cell = line[:, x0:x1]
        ys = np.nonzero(cell.sum(axis=1))[0]
        gy0, gy1 = ys.min(), ys.max() + 1
        gh = gy1 - gy0
        if gh < 0.5 * H:
            if gy1 <= 0.6 * H:
                glyphs.append(("'", x0, x1)); confs.append(1.0)
            continue  # dust / a dot separator
        ch, c = _decode_digit(cell[gy0:gy1])
        glyphs.append((ch, x0, x1)); confs.append(c)

    for ax0, ax1 in apostrophes:
        glyphs.append(("'", ax0, ax1)); confs.append(1.0)
    glyphs.sort(key=lambda g: g[1])
    if not glyphs:
        return [], 0.0
    digit_w = np.median([g[2] - g[1] for g in glyphs if g[0] not in "'1"] or [H * 0.6])
    groups, cur, last_x1 = [], "", None
    for ch, x0, x1 in glyphs:
        if ch == "1":  # a 7-segment '1' is drawn in the right half of its cell
            x0 = min(x0, x1 - int(digit_w))
        if last_x1 is not None and x0 - last_x1 > 0.55 * digit_w and cur and cur[-1] != "'":
            groups.append(cur); cur = ""
        cur += ch
        last_x1 = x1
    if cur:
        groups.append(cur)
    conf = float(np.mean(confs)) if confs else 0.0
    if any("?" in g for g in groups):
        conf *= 0.3
    return groups, conf


def _year(n: int) -> int:
    cur = dt.date.today().year
    if n >= 100:
        return n
    y = 1900 + n if n >= 30 else 2000 + n
    return y if y <= cur else y - 100


ORDERS = {"auto": None, "YMD": (0, 1, 2), "MDY": (2, 0, 1), "DMY": (2, 1, 0)}


def parse_groups(groups: list[str], order: str = "auto") -> tuple[dt.date | None, float]:
    """Turn digit groups into a date. Returns (date, plausibility 0..1).
    order: the camera's imprint order if known ("YMD", "MDY", "DMY"), else "auto"."""
    nums, ap = [], None
    for i, g in enumerate(groups):
        if "'" in g:
            ap = len(nums)
        d = re.sub(r"\D", "", g)
        if d:
            # A group like "985" could be "98 5" glued together; keep raw for now.
            nums.append(d)
    if len(nums) == 2:
        # e.g. "'98" "523"? or "5 23" + year glued; try splitting the longer one.
        alt = []
        for n in nums:
            if len(n) in (3, 4) and not (len(n) == 4 and n.startswith(("19", "20"))):
                alt += [n[:-2], n[-2:]] if len(n) == 4 else [n[0], n[1:]]
            else:
                alt.append(n)
        nums = alt
    if len(nums) != 3:
        return None, 0.0
    a, b, c = (int(x) for x in nums)

    cands = []  # (y, m, d, score)
    if ORDERS.get(order):
        iy, im, idd = ORDERS[order]
        v = (a, b, c)
        cands.append((v[iy], v[im], v[idd], 1.0))
    if ap == 0 or a > 31:
        cands.append((a, b, c, 1.0))          # 'YY M D   (most Japanese cameras)
    if ap == 2 or c > 31:
        cands.append((c, a, b, 0.9))          # M D 'YY  (US)
        cands.append((c, b, a, 0.8))          # D M 'YY  (EU / India)
    if not cands:  # ambiguous, e.g. 05 06 07
        cands = [(a, b, c, 0.5), (c, a, b, 0.45), (c, b, a, 0.4)]
    valid = []
    for y, m, d, s in cands:
        try:
            date = dt.date(_year(y), m, d)
        except ValueError:
            continue
        if date > dt.date.today() or date.year < 1970:
            continue
        valid.append((date, s))
    if not valid:
        return None, 0.0
    date, s = valid[0]
    # Two readings both possible (e.g. 3 5 '86 = 3 May or 5 Mar)? Then it needs a human.
    if order == "auto" and any(v[0] != date and v[1] >= 0.75 * s for v in valid[1:]):
        s = min(s, 0.45)
    return date, s


def _tesseract_line(img: np.ndarray) -> list[str]:
    try:
        import pytesseract
    except ImportError:
        return []
    try:
        big = cv2.resize(img, None, fx=60 / max(1, img.shape[0]), fy=60 / max(1, img.shape[0]))
        big = cv2.dilate(big, np.ones((3, 3), np.uint8), iterations=2)
        big = cv2.copyMakeBorder(255 - big, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=255)
        txt = pytesseract.image_to_string(big, config="--psm 7 -c tessedit_char_whitelist=0123456789'.-/ ")
    except Exception:
        return []
    return [t for t in re.split(r"[\s.\-/]+", txt.strip()) if t]


def read_date(photo_bgr: np.ndarray, order: str = "auto") -> DateResult | None:
    """Look for a date imprint in any corner of the photo. None if not found."""
    best: DateResult | None = None
    for k in range(4):
        img = np.ascontiguousarray(np.rot90(photo_bgr, k))
        H, W = img.shape[:2]
        y0, x0 = int(H * 0.60), int(W * 0.25)
        region = img[y0:, x0:]
        mask = _imprint_mask(region, min(H, W))
        if cv2.countNonZero(mask) < 30:
            continue
        for (x, y, w, h, _) in _line_candidates(mask, min(H, W)):
            pad = max(2, h // 6)
            line = _clean_line(mask[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad].copy(), h)
            groups, conf = _read_line_7seg(line)
            date, plaus = parse_groups(groups, order)
            method = "7seg"
            if date is None:
                tg = _tesseract_line(line)
                date, plaus = parse_groups(tg, order)
                if date is not None:
                    groups, conf, method = tg, 0.6, "tesseract"
            if date is None:
                continue
            score = conf * plaus
            if best is None or score > best.confidence:
                best = DateResult(date, " ".join(groups), round(score, 2), method, k)
    return best
