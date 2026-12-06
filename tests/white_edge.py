"""Prints whose picture content is white right up to the paper edge (blown-out sky, snow, wall).
shadow = darkness of the paper-edge line (0 = invisible edge, the worst case)."""
import sys, os, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_synthetic import make_photo
from detector import detect_photos, draw_detections

def white_sky(photo, frac, side, seed):
    """Make a band along one side fade into near-white (like an over-exposed sky)."""
    h, w = photo.shape[:2]
    rng = np.random.default_rng(seed)
    out = photo.astype(np.float32)
    n = int((h if side in "tb" else w) * frac)
    ramp = np.clip(np.linspace(1.6, -0.2, n), 0, 1) ** 0.7  # 1 = white at the edge
    white = np.array([248, 249, 250], np.float32) + rng.normal(0, 1.5, (h, w, 3))
    if side == "t":   a = np.zeros((h, 1)); a[:n, 0] = ramp
    elif side == "b": a = np.zeros((h, 1)); a[h - n:, 0] = ramp[::-1]
    elif side == "l": a = np.zeros((1, w)); a[0, :n] = ramp
    else:             a = np.zeros((1, w)); a[0, w - n:] = ramp[::-1]
    a = a[..., None]
    return np.clip(out * (1 - a) + white * a, 0, 255).astype(np.uint8)

def place(bed, photo, cx, cy, angle, shadow):
    h, w = photo.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1]); nw, nh = int(h * s + w * c) + 4, int(h * c + w * s) + 4
    M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
    rot = cv2.warpAffine(photo, M, (nw, nh), borderMode=cv2.BORDER_REPLICATE); mask = cv2.warpAffine(np.full((h, w), 255, np.uint8), M, (nw, nh))
    edge = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    x0, y0 = int(cx - nw / 2), int(cy - nh / 2); roi = bed[y0:y0 + nh, x0:x0 + nw]
    roi[mask > 128] = rot[mask > 128]
    if shadow:
        roi[edge > 0] = np.clip(roi[edge > 0].astype(int) - shadow, 0, 255).astype(np.uint8)

def scan(prints, shadow, bg=250, dpi=300):
    W, H = int(8.5 * dpi), int(11.7 * dpi)
    bed = np.clip(bg + np.random.default_rng(1).normal(0, 2, (H, W, 3)), 0, 255).astype(np.uint8)
    truth = []
    for i, (pw, ph, cx, cy, ang, side, frac) in enumerate(prints):
        p = make_photo(int(pw * dpi), int(ph * dpi), 40 + i)
        if side: p = white_sky(p, frac, side, i)
        place(bed, p, cx * dpi, cy * dpi, ang, shadow)
        truth.append(p.shape[0] * p.shape[1])
    return bed, truth

LAYOUT = [(6, 4, 3.4, 2.4, 3, "t", 0.35), (4, 6, 2.3, 7.6, -4, "l", 0.3), (3.5, 5, 6.4, 7.8, 6, "r", 0.45)]
if __name__ == "__main__":
    bg = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    for shadow in (0, 4, 10, 25):
        bed, truth = scan(LAYOUT, shadow, bg)
        d = detect_photos(bed)
        got = sorted(x.image.shape[0] * x.image.shape[1] for x in d)
        ratio = [round(g / t, 2) for g, t in zip(got, sorted(truth))] if len(got) == len(truth) else f"{len(got)} found"
        print(f"bg={bg} edge-shadow={shadow:>2}: area found / true area = {ratio}")
        cv2.imwrite(f"/tmp/white_{bg}_{shadow}.jpg", cv2.resize(draw_detections(bed, d), None, fx=0.25, fy=0.25))
