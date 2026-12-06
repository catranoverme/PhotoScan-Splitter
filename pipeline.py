"""
Scan image in -> individual photos out (JPEG + EXIF date + log line).
Also handles PDFs / image files, so scans you already have can be processed too.
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
import re
from dataclasses import dataclass, field

import cv2
import numpy as np
import piexif
from PIL import Image

from datestamp import read_date
from detector import detect_photos, draw_detections

CONF_THRESHOLD = 0.5  # below this, a date is not written; the photo is flagged for review


@dataclass
class Settings:
    output_dir: str
    date_order: str = "auto"         # auto | YMD | MDY | DMY
    fallback_date: str = ""          # e.g. "1995" or "1995-06" or "1995-06-12" when no imprint is found
    jpeg_quality: int = 95
    save_full_scan: bool = False     # also keep the whole-bed scan (useful while testing)
    min_area_frac: float = 0.012     # smallest photo, as a share of the bed area


@dataclass
class SavedPhoto:
    path: str
    date: dt.date | None
    date_source: str                 # "imprint", "fallback", "none", "review"
    imprint_text: str = ""
    confidence: float = 0.0


@dataclass
class BatchResult:
    photos: list[SavedPhoto] = field(default_factory=list)
    preview: np.ndarray | None = None  # full scan with numbered boxes


def _parse_fallback(s: str) -> dt.date | None:
    s = s.strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y"):
        try:
            return dt.datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    return None


def _counter_path(folder: str) -> str:
    return os.path.join(folder, ".photoscan_counter.json")


def _next_index(folder: str) -> int:
    p = _counter_path(folder)
    n = 0
    try:
        with open(p) as f:
            n = json.load(f).get("next", 0)
    except Exception:
        # Fall back to scanning existing names so we never overwrite.
        for name in os.listdir(folder):
            m = re.search(r"_(\d{5})\.jpg$", name)
            if m:
                n = max(n, int(m.group(1)) + 1)
    return max(n, 1)


def _save_index(folder: str, n: int) -> None:
    try:
        with open(_counter_path(folder), "w") as f:
            json.dump({"next": n}, f)
    except OSError:
        pass


def _exif_bytes(date: dt.date | None, note: str) -> bytes:
    now = dt.datetime.now().strftime("%Y:%m:%d %H:%M:%S")
    zeroth = {
        piexif.ImageIFD.Software: b"PhotoScan Splitter",
        piexif.ImageIFD.ImageDescription: note.encode("ascii", "replace"),
    }
    exif = {piexif.ExifIFD.DateTimeDigitized: now.encode()}
    if date:
        stamp = date.strftime("%Y:%m:%d 12:00:00").encode()
        zeroth[piexif.ImageIFD.DateTime] = stamp
        exif[piexif.ExifIFD.DateTimeOriginal] = stamp
    exif[piexif.ExifIFD.UserComment] = b"ASCII\0\0\0" + note.encode("ascii", "replace")
    return piexif.dump({"0th": zeroth, "Exif": exif})


def _write_jpeg(path: str, bgr: np.ndarray, quality: int, exif: bytes, dpi: int | None) -> None:
    img = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    kw = {"quality": quality, "exif": exif, "subsampling": 0}
    if dpi:
        kw["dpi"] = (dpi, dpi)
    img.save(path, "JPEG", **kw)


def _set_file_time(path: str, date: dt.date) -> None:
    """Make Explorer's 'Date modified' match too (handy for sorting)."""
    ts = dt.datetime(date.year, date.month, date.day, 12).timestamp()
    try:
        os.utime(path, (ts, ts))
    except (OSError, OverflowError, ValueError):
        pass


def process_scan(scan_bgr: np.ndarray, settings: Settings, source_name: str = "scan", dpi: int | None = None) -> BatchResult:
    os.makedirs(settings.output_dir, exist_ok=True)
    photos = detect_photos(scan_bgr, min_area_frac=settings.min_area_frac)
    result = BatchResult(preview=draw_detections(scan_bgr, photos))
    fallback = _parse_fallback(settings.fallback_date)
    idx = _next_index(settings.output_dir)
    stamp_now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if settings.save_full_scan:
        cv2.imwrite(os.path.join(settings.output_dir, f"_fullscan_{idx:05d}.jpg"), scan_bgr,
                    [cv2.IMWRITE_JPEG_QUALITY, 90])

    log_rows = []
    for p in photos:
        r = read_date(p.image, settings.date_order)
        image = p.image
        if r and r.confidence >= CONF_THRESHOLD and r.rot90 % 4:
            # Imprints sit bottom-right of the film frame. If turning the print that way
            # gives a landscape picture, that is the way up it was shot.
            turned = np.ascontiguousarray(np.rot90(image, r.rot90))
            if turned.shape[1] > turned.shape[0]:
                image = turned
        if r and r.confidence >= CONF_THRESHOLD:
            date, source, note = r.date, "imprint", f"Date read from print imprint '{r.text}'"
        elif r:
            date, source, note = fallback, "review", f"Unsure date imprint '{r.text}' (guess {r.date})"
        elif fallback:
            date, source, note = fallback, "fallback", "No imprint; batch date applied"
        else:
            date, source, note = None, "none", "No date imprint found"

        if date and source == "imprint":
            prefix = date.strftime("%Y-%m-%d")
        elif date:
            prefix = settings.fallback_date.strip()   # as precise as the user typed it
        else:
            prefix = "undated"
        if source == "review":
            prefix = "CHECK_" + r.date.isoformat()  # the best guess, for a quick check
        path = os.path.join(settings.output_dir, f"{prefix}_{idx:05d}.jpg")
        _write_jpeg(path, image, settings.jpeg_quality, _exif_bytes(date, note), dpi)
        if date:
            _set_file_time(path, date)
        sp = SavedPhoto(path, date, source, r.text if r else "", r.confidence if r else 0.0)
        result.photos.append(sp)
        log_rows.append([stamp_now, source_name, os.path.basename(path), date.isoformat() if date else "",
                         source, sp.imprint_text, f"{sp.confidence:.2f}", f"{p.angle:.1f}"])
        idx += 1
    _save_index(settings.output_dir, idx)

    log = os.path.join(settings.output_dir, "scan_log.csv")
    new = not os.path.exists(log)
    try:
        with open(log, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["scanned_at", "source", "file", "date", "date_source", "imprint_read", "confidence", "tilt_deg"])
            w.writerows(log_rows)
    except OSError:
        pass
    return result


def load_any(path: str, render_dpi: int = 300) -> list[tuple[np.ndarray, int | None]]:
    """Load an image file or every page of a PDF as BGR images."""
    if path.lower().endswith(".pdf"):
        import pymupdf
        out = []
        with pymupdf.open(path) as doc:
            for page in doc:
                imgs = page.get_images(full=True)
                bgr = None
                if len(imgs) == 1:  # a scanner PDF: one embedded image per page -> use it untouched
                    try:
                        pix = pymupdf.Pixmap(doc, imgs[0][0])
                        if pix.n - pix.alpha >= 3 or pix.n == 1:
                            if pix.colorspace and pix.colorspace.n not in (1, 3):
                                pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                            arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
                            arr = arr[..., :3] if pix.n >= 3 else cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
                            bgr = cv2.cvtColor(np.ascontiguousarray(arr), cv2.COLOR_RGB2BGR)
                            dpi = int(round(pix.w / (page.rect.width / 72))) if page.rect.width else None
                    except Exception:
                        bgr = None
                if bgr is None:
                    pix = page.get_pixmap(dpi=render_dpi)
                    arr = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.w, pix.n)
                    bgr = cv2.cvtColor(arr[..., :3], cv2.COLOR_RGB2BGR)
                    dpi = render_dpi
                # Respect page rotation set in the PDF.
                rot = page.rotation % 360
                if rot:
                    bgr = np.ascontiguousarray(np.rot90(bgr, -rot // 90))
                out.append((bgr, dpi))
        return out
    data = np.fromfile(path, np.uint8)  # works with non-ASCII Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read {path}")
    return [(img, None)]


def rotate_file(path: str, clockwise: bool = True) -> None:
    """Turn a saved photo 90 degrees, keeping its EXIF."""
    with Image.open(path) as im:
        exif = im.info.get("exif", b"")
        dpi = im.info.get("dpi")
        out = im.transpose(Image.Transpose.ROTATE_270 if clockwise else Image.Transpose.ROTATE_90)
        out.load()
    st = os.stat(path)
    kw = {"quality": 95, "exif": exif, "subsampling": 0}
    if dpi:
        kw["dpi"] = dpi
    out.save(path, "JPEG", **kw)
    os.utime(path, (st.st_atime, st.st_mtime))
