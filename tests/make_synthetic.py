"""Generate fake flatbed scans with tilted prints and orange 7-segment date imprints."""
import sys, os
import cv2
import numpy as np

SEGS = {  # a b c d e f g
    "0": "abcdef", "1": "bc", "2": "abdeg", "3": "abcdg", "4": "bcfg",
    "5": "acdfg", "6": "acdefg", "7": "abc", "8": "abcdefg", "9": "abcdfg",
}


def draw_7seg(canvas, text, x, y, h, color, slant=0.15, thick=None):
    w = int(h * 0.55)
    t = thick or max(2, h // 8)
    cx = x
    for ch in text:
        if ch == " ":
            cx += int(w * 0.9); continue
        if ch == "'":
            p = lambda px, py: (int(px + slant * (y + h - py)), int(py))
            cv2.line(canvas, p(cx + t, y), p(cx + t // 2, y + h * 0.3), color, t)
            cx += int(w * 0.8); continue
        segs = SEGS[ch]
        def P(fx, fy):
            px, py = cx + fx * w, y + fy * h
            return (int(px + slant * (y + h - py)), int(py))
        lines = {
            "a": ((0.1, 0), (0.9, 0)), "b": ((1, 0.06), (1, 0.46)), "c": ((1, 0.54), (1, 0.94)),
            "d": ((0.1, 1), (0.9, 1)), "e": ((0, 0.54), (0, 0.94)), "f": ((0, 0.06), (0, 0.46)),
            "g": ((0.1, 0.5), (0.9, 0.5)),
        }
        for s in segs:
            a, b = lines[s]
            cv2.line(canvas, P(*a), P(*b), color, t)
        cx += int(w * 1.5)
    return canvas


def make_photo(w, h, seed, stamp=None, white_border=False):
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    c1, c2 = rng.integers(20, 200, 3), rng.integers(20, 200, 3)
    for yy in range(h):
        img[yy] = (c1 * (1 - yy / h) + c2 * yy / h).astype(np.uint8)
    for _ in range(25):
        cv2.circle(img, tuple(int(v) for v in rng.integers(0, [w, h])), int(rng.integers(10, w // 5)),
                   tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    img = cv2.GaussianBlur(img, (0, 0), 3)
    img = np.clip(img.astype(int) + rng.normal(0, 6, img.shape), 0, 255).astype(np.uint8)
    if stamp:
        sh = int(min(w, h) * 0.045)
        layer = np.zeros_like(img)
        dw = int(sh * 0.55)
        tw = sum(int(dw * (0.9 if c == " " else 0.8 if c == "'" else 1.5)) for c in stamp)
        draw_7seg(layer, stamp, int(w * 0.93) - tw, int(h * 0.88), sh, (40, 130, 255))
        glow = cv2.GaussianBlur(layer, (0, 0), 1.5)
        # imprint = extra light on the film: additive, mostly red/orange
        img = np.clip(img.astype(int) * (1 - (glow[..., 2:3] > 60) * 0.6) + glow.astype(int), 0, 255).astype(np.uint8)
    if white_border:
        b = int(min(w, h) * 0.05)
        img = cv2.copyMakeBorder(img[b:-b, b:-b], b, b, b, b, cv2.BORDER_CONSTANT, value=(245, 245, 242))
    return img


def place(bed, photo, cx, cy, angle):
    h, w = photo.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
    M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
    rot = cv2.warpAffine(photo, M, (nw, nh), borderValue=(0, 0, 0))
    mask = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (nw, nh))
    # slight shadow at the edge, like a real scan
    edge = cv2.morphologyEx(cv2.copyMakeBorder(mask, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=0),
                            cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))[2:-2, 2:-2]
    x0, y0 = int(cx - nw / 2), int(cy - nh / 2)
    roi = bed[y0:y0 + nh, x0:x0 + nw]
    roi[mask > 0] = rot[mask > 0]
    roi[edge > 0] = (roi[edge > 0] * 0.8).astype(np.uint8)


def make_scan(path, layout, dpi=300):
    W, H = int(8.5 * dpi), int(11.7 * dpi)
    bed = np.full((H, W, 3), 250, np.uint8)
    bed = np.clip(bed.astype(int) + np.random.default_rng(1).normal(0, 2, bed.shape), 0, 255).astype(np.uint8)
    for i, (pw, ph, cx, cy, ang, stamp, wb) in enumerate(layout):
        place(bed, make_photo(int(pw * dpi), int(ph * dpi), i + 7, stamp, wb), cx * dpi, cy * dpi, ang)
    cv2.imwrite(path, bed)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "synthetic"
    os.makedirs(out, exist_ok=True)
    # 3 prints: 6x4 landscape, 4x6 portrait (stamp rotated), 5x3.5 white border, hastily tilted
    make_scan(f"{out}/scan_a.png", [
        (6, 4, 3.4, 2.4, 0.5, "'98 5 23", False),
        (4, 6, 2.4, 7.5, -3, "'03 12 7", False),
        (3.5, 2.5, 6.4, 7.0, 7, "8 14 '91", True),
    ])
    # 2 prints almost touching + 1 without stamp
    make_scan(f"{out}/scan_b.png", [
        (6, 4, 3.3, 2.4, -0.3, "'87 10 2", False),
        (6, 4, 3.32, 6.42, 0, None, True),
        (3, 2, 6.8, 9.8, -8, "'95 1 30", False),
    ])
