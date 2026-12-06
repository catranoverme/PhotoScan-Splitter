"""Command-line batch: split every PDF / image in a folder.
   python process_folder.py <input folder or file> <output folder> [--order YMD|MDY|DMY] [--fallback 1995]"""
import argparse, glob, os
from pipeline import Settings, load_any, process_scan

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out")
ap.add_argument("--order", default="auto"); ap.add_argument("--fallback", default="")
a = ap.parse_args()
files = [a.src] if os.path.isfile(a.src) else sorted(
    f for e in ("pdf", "jpg", "jpeg", "png", "tif", "tiff", "bmp") for f in glob.glob(os.path.join(a.src, f"*.{e}")))
st = Settings(output_dir=a.out, date_order=a.order, fallback_date=a.fallback, save_full_scan=False)
total = 0
for f in files:
    for img, dpi in load_any(f):
        res = process_scan(img, st, os.path.basename(f), dpi)
        total += len(res.photos)
        print(f"{os.path.basename(f)}: {len(res.photos)} photo(s) -> " + ", ".join(os.path.basename(p.path) for p in res.photos))
print(f"Total: {total} photos in {a.out}")
