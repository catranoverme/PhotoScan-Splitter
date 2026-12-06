"""
PhotoScan Splitter: put several prints on the scanner, press Space, get one dated JPEG per print.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

from pipeline import Settings, load_any, process_scan, rotate_file
import scanner

APP = "PhotoScan Splitter"
CFG_DIR = os.path.join(os.environ.get("APPDATA", os.path.expanduser("~")), "PhotoScanSplitter")
CFG = os.path.join(CFG_DIR, "settings.json")
ORDERS = [("Auto-detect", "auto"), ("'YY M D  (most Japanese cameras)", "YMD"),
          ("M D 'YY  (US style)", "MDY"), ("D M 'YY  (India / Europe style)", "DMY")]

BG, PANEL, ACCENT, OK, WARN, ERR, FG, MUTED = "#16181d", "#1f232b", "#3b82f6", "#22c55e", "#f59e0b", "#ef4444", "#e5e7eb", "#9ca3af"


def beep(kind: str):
    try:
        import winsound
        if kind == "ok":
            winsound.Beep(1046, 90); winsound.Beep(1318, 120)
        elif kind == "warn":
            winsound.Beep(523, 250)
        else:
            winsound.MessageBeep(winsound.MB_ICONHAND)
    except Exception:
        pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP)
        self.geometry("1180x760")
        self.minsize(900, 600)
        self.configure(bg=BG)
        self.q: queue.Queue = queue.Queue()
        self.busy = False
        self.last_batch: list[str] = []
        self.session_count = 0
        self.scanners: list[tuple[str, str]] = []
        self._thumbs = []
        self.cfg = self._load_cfg()
        self._build()
        self.after(100, self._poll)
        self.after(300, self.refresh_scanners)
        self.bind("<space>", self._key_scan)
        self.bind("<Return>", self._key_scan)

    def _key_scan(self, event):
        if isinstance(event.widget, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return  # typing in a field, not a scan request
        self.start_scan()
        return "break"

    # ---------- settings ----------
    def _load_cfg(self):
        d = {"output_dir": os.path.join(os.path.expanduser("~"), "Pictures", "Scanned Photos"),
             "dpi": 600, "date_order": "auto", "fallback_date": "", "save_full_scan": False}
        try:
            with open(CFG) as f:
                d.update(json.load(f))
        except Exception:
            pass
        return d

    def _save_cfg(self):
        self.cfg.update(output_dir=self.out_var.get(), dpi=int(self.dpi_var.get()),
                        date_order=dict((a, b) for a, b in ORDERS)[self.order_var.get()],
                        fallback_date=self.fallback_var.get().strip(),
                        save_full_scan=bool(self.full_var.get()))
        try:
            os.makedirs(CFG_DIR, exist_ok=True)
            with open(CFG, "w") as f:
                json.dump(self.cfg, f, indent=1)
        except OSError:
            pass

    def _settings(self) -> Settings:
        self._save_cfg()
        return Settings(output_dir=self.cfg["output_dir"], date_order=self.cfg["date_order"],
                        fallback_date=self.cfg["fallback_date"], save_full_scan=self.cfg["save_full_scan"])

    # ---------- UI ----------
    def _build(self):
        st = ttk.Style(self)
        st.theme_use("clam")
        st.configure(".", background=BG, foreground=FG, fieldbackground=PANEL, font=("Segoe UI", 10))
        st.configure("TLabel", background=BG, foreground=FG)
        st.configure("Muted.TLabel", foreground=MUTED)
        st.configure("TButton", background=PANEL, foreground=FG, borderwidth=0, padding=(10, 6))
        st.map("TButton", background=[("active", "#2b313c")])
        st.configure("TCheckbutton", background=BG, foreground=FG)
        st.configure("TCombobox", fieldbackground=PANEL, background=PANEL, foreground=FG, arrowcolor=FG)
        self.option_add("*TCombobox*Listbox.background", PANEL)
        self.option_add("*TCombobox*Listbox.foreground", FG)

        top = tk.Frame(self, bg=BG); top.pack(fill="x", padx=16, pady=(14, 6))
        # Row 1: folder
        r1 = tk.Frame(top, bg=BG); r1.pack(fill="x")
        ttk.Label(r1, text="Save to").pack(side="left")
        self.out_var = tk.StringVar(value=self.cfg["output_dir"])
        ttk.Entry(r1, textvariable=self.out_var, width=60).pack(side="left", padx=8, fill="x", expand=True)
        ttk.Button(r1, text="Browse…", command=self.pick_folder).pack(side="left")
        ttk.Button(r1, text="Open folder", command=self.open_folder).pack(side="left", padx=(6, 0))

        # Row 2: scanner + options
        r2 = tk.Frame(top, bg=BG); r2.pack(fill="x", pady=(10, 0))
        ttk.Label(r2, text="Scanner").pack(side="left")
        self.scanner_var = tk.StringVar()
        self.scanner_box = ttk.Combobox(r2, textvariable=self.scanner_var, width=30, state="readonly")
        self.scanner_box.pack(side="left", padx=8)
        ttk.Button(r2, text="↻", width=3, command=self.refresh_scanners).pack(side="left")
        ttk.Label(r2, text="Resolution").pack(side="left", padx=(16, 0))
        self.dpi_var = tk.StringVar(value=str(self.cfg["dpi"]))
        self.dpi_box = ttk.Combobox(r2, textvariable=self.dpi_var, values=["300", "600", "1200"], width=6,
                                    state="readonly")
        self.dpi_box.pack(side="left", padx=8)
        ttk.Label(r2, text="dpi", style="Muted.TLabel").pack(side="left")

        r3 = tk.Frame(top, bg=BG); r3.pack(fill="x", pady=(10, 0))
        ttk.Label(r3, text="Date imprint style").pack(side="left")
        inv = dict((b, a) for a, b in ORDERS)
        self.order_var = tk.StringVar(value=inv.get(self.cfg["date_order"], ORDERS[0][0]))
        ttk.Combobox(r3, textvariable=self.order_var, values=[a for a, _ in ORDERS], width=32,
                     state="readonly").pack(side="left", padx=8)
        ttk.Label(r3, text="Date for undated prints").pack(side="left", padx=(16, 0))
        self.fallback_var = tk.StringVar(value=self.cfg["fallback_date"])
        ttk.Entry(r3, textvariable=self.fallback_var, width=12).pack(side="left", padx=8)
        ttk.Label(r3, text="e.g. 1994 or 1994-06 (leave blank for none)", style="Muted.TLabel").pack(side="left")
        self.full_var = tk.BooleanVar(value=self.cfg["save_full_scan"])
        ttk.Checkbutton(r3, text="Keep full scan too", variable=self.full_var).pack(side="right")

        # Big action row
        act = tk.Frame(self, bg=BG); act.pack(fill="x", padx=16, pady=10)
        self.scan_btn = tk.Button(act, text="SCAN   (Space)", font=("Segoe UI Semibold", 18), bg=ACCENT, fg="white",
                                  activebackground="#2563eb", activeforeground="white", relief="flat",
                                  padx=28, pady=10, cursor="hand2", command=self.start_scan)
        self.scan_btn.pack(side="left")
        side = tk.Frame(act, bg=BG); side.pack(side="left", padx=14)
        ttk.Button(side, text="Process PDF / image files…", command=self.pick_files).pack(anchor="w")
        ttk.Button(side, text="Undo last batch", command=self.undo_last).pack(anchor="w", pady=(6, 0))
        self.status = tk.Label(act, text="Ready. Lay photos on the glass with a small gap, close the lid, press Space.",
                               font=("Segoe UI", 13), bg=BG, fg=MUTED, anchor="w", justify="left", wraplength=560)
        self.status.pack(side="left", fill="x", expand=True, padx=10)
        self.counter = tk.Label(act, text="0 photos this session", font=("Segoe UI", 10), bg=BG, fg=MUTED)
        self.counter.pack(side="right")

        # Preview area
        body = tk.Frame(self, bg=BG); body.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        left = tk.Frame(body, bg=PANEL); left.pack(side="left", fill="both", expand=True)
        tk.Label(left, text="Last scan", bg=PANEL, fg=MUTED, anchor="w").pack(fill="x", padx=10, pady=(8, 0))
        self.preview = tk.Label(left, bg=PANEL); self.preview.pack(fill="both", expand=True, padx=10, pady=10)
        right = tk.Frame(body, bg=PANEL, width=430); right.pack(side="left", fill="both", padx=(12, 0))
        right.pack_propagate(False)
        tk.Label(right, text="Saved photos", bg=PANEL, fg=MUTED, anchor="w").pack(fill="x", padx=10, pady=(8, 0))
        self.thumbs = tk.Frame(right, bg=PANEL); self.thumbs.pack(fill="both", expand=True, padx=10, pady=10)

    # ---------- actions ----------
    def set_status(self, text, color=MUTED):
        self.status.config(text=text, fg=color)

    def pick_folder(self):
        d = filedialog.askdirectory(initialdir=self.out_var.get() or os.path.expanduser("~"))
        if d:
            self.out_var.set(d); self._save_cfg()

    def open_folder(self):
        d = self.out_var.get()
        os.makedirs(d, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(d)
        else:
            subprocess.Popen(["xdg-open", d])

    def refresh_scanners(self):
        def work():
            try:
                found = scanner.list_scanners()
                self.q.put(("scanners", found))
                if found:
                    self.q.put(("dpis", scanner.supported_resolutions(found[0][0])))
            except Exception as e:
                self.q.put(("scanners_err", str(e)))
        threading.Thread(target=work, daemon=True).start()

    def _device_id(self):
        name = self.scanner_var.get()
        for did, n in self.scanners:
            if n == name:
                return did
        return self.scanners[0][0] if self.scanners else None

    def start_scan(self):
        if self.busy:
            return
        did = self._device_id()
        if not did:
            self.set_status("No scanner found. Plug it in, switch it on, then press ↻.", ERR)
            beep("err"); return
        settings, dpi = self._settings(), int(self.dpi_var.get())
        self._run(f"Scanning at {dpi} dpi…", lambda: [(scanner.scan(did, dpi), dpi, "scanner")], settings)

    def pick_files(self):
        if self.busy:
            return
        files = filedialog.askopenfilenames(title="Choose scans",
                                            filetypes=[("Scans", "*.pdf *.jpg *.jpeg *.png *.tif *.tiff *.bmp"), ("All", "*.*")])
        if not files:
            return
        settings = self._settings()

        def load():
            out = []
            for f in files:
                for img, dpi in load_any(f):
                    out.append((img, dpi, os.path.basename(f)))
            return out
        self._run(f"Loading {len(files)} file(s)…", load, settings)

    def _run(self, msg, get_images, settings):
        self.busy = True
        self.scan_btn.config(state="disabled", bg="#334155")
        self.set_status(msg, FG)

        def work():
            t0 = time.time()
            try:
                images = get_images()
                saved, preview = [], None
                for i, (img, dpi, src) in enumerate(images, 1):
                    self.q.put(("status", f"Finding photos… ({i}/{len(images)})" if len(images) > 1 else "Finding photos…"))
                    res = process_scan(img, settings, src, dpi)
                    saved += res.photos
                    preview = res.preview
                self.q.put(("done", saved, preview, time.time() - t0))
            except scanner.ScannerError as e:
                self.q.put(("error", str(e)))
            except Exception as e:
                self.q.put(("error", f"Something went wrong: {e}"))
        threading.Thread(target=work, daemon=True).start()

    def undo_last(self):
        if self.busy or not self.last_batch:
            return
        if not messagebox.askyesno(APP, f"Delete the {len(self.last_batch)} photo(s) saved from the last scan?"):
            return
        for p in self.last_batch:
            try:
                os.remove(p)
            except OSError:
                pass
        self.session_count -= len(self.last_batch)
        self.counter.config(text=f"{self.session_count} photos this session")
        self.last_batch = []
        for w in self.thumbs.winfo_children():
            w.destroy()
        self.set_status("Last batch deleted. Rearrange and scan again.", WARN)

    # ---------- results ----------
    def _poll(self):
        try:
            while True:
                m = self.q.get_nowait()
                kind = m[0]
                if kind == "status":
                    self.set_status(m[1], FG)
                elif kind == "scanners":
                    self.scanners = m[1]
                    self.scanner_box["values"] = [n for _, n in self.scanners]
                    if self.scanners:
                        if self.scanner_var.get() not in self.scanner_box["values"]:
                            self.scanner_var.set(self.scanners[0][1])
                    else:
                        self.scanner_var.set("")
                        self.set_status("No scanner found yet. You can still process PDF / image files.", MUTED)
                elif kind == "dpis":
                    vals = [str(v) for v in m[1] if 150 <= v <= 1200] or ["300", "600"]
                    self.dpi_box["values"] = vals
                    if self.dpi_var.get() not in vals:
                        self.dpi_var.set("600" if "600" in vals else vals[-1])
                elif kind == "scanners_err":
                    self.set_status(m[1], MUTED)
                elif kind == "error":
                    self._finish()
                    self.set_status(m[1], ERR); beep("err")
                elif kind == "done":
                    self._finish()
                    self._show(*m[1:])
        except queue.Empty:
            pass
        self.after(100, self._poll)

    def _finish(self):
        self.busy = False
        self.scan_btn.config(state="normal", bg=ACCENT)

    def _show(self, saved, preview, secs):
        self.last_batch = [s.path for s in saved]
        self.session_count += len(saved)
        self.counter.config(text=f"{self.session_count} photos this session")
        if preview is not None:
            self._set_image(self.preview, preview, (self.preview.winfo_width() - 4, self.preview.winfo_height() - 4))
        for w in self.thumbs.winfo_children():
            w.destroy()
        self._thumbs = []
        if not saved:
            self.set_status("No photos found on the glass. Check they're face-down and the lid is closed.", WARN)
            beep("warn"); return
        dated = sum(1 for s in saved if s.date_source == "imprint")
        check = sum(1 for s in saved if s.date_source == "review")
        msg = f"✓ Done: saved {len(saved)} photo{'s' * (len(saved) != 1)}"
        msg += f", {dated} dated from imprint" if dated else ""
        msg += f", {check} to check (CHECK_ in name)" if check else ""
        msg += f"  ·  {secs:.0f}s. Swap photos and press Space."
        self.set_status(msg + "\nClick a thumbnail to rotate it (right-click: other way).", OK if not check else WARN)
        beep("ok")
        cols = 2
        for i, s in enumerate(saved):
            cell = tk.Frame(self.thumbs, bg=PANEL)
            cell.grid(row=i // cols, column=i % cols, padx=6, pady=6, sticky="n")
            lbl = tk.Label(cell, bg=PANEL, cursor="hand2"); lbl.pack()
            self._load_thumb(lbl, s.path)
            lbl.bind("<Button-1>", lambda e, p=s.path, l=lbl: self._rotate(p, l, True))
            lbl.bind("<Button-3>", lambda e, p=s.path, l=lbl: self._rotate(p, l, False))
            when = s.date.isoformat() if s.date and s.date_source == "imprint" else (
                f"check: {s.imprint_text}" if s.date_source == "review" else ("batch date" if s.date else "no date"))
            color = OK if s.date_source == "imprint" else (WARN if s.date_source == "review" else MUTED)
            tk.Label(cell, text=f"{i + 1}. {when}", bg=PANEL, fg=color, font=("Segoe UI", 9)).pack()

    def _load_thumb(self, lbl, path):
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if img is not None:
            self._set_image(lbl, img, (190, 150), keep=True)

    def _rotate(self, path, lbl, cw):
        try:
            rotate_file(path, cw)
            self._load_thumb(lbl, path)
        except Exception as e:
            self.set_status(f"Couldn't rotate: {e}", ERR)

    def _set_image(self, widget, bgr, box, keep=False):
        bw, bh = max(box[0], 100), max(box[1], 100)
        h, w = bgr.shape[:2]
        s = min(bw / w, bh / h)
        small = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        tkimg = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        widget.config(image=tkimg)
        widget.image = tkimg
        if keep:
            self._thumbs.append(tkimg)


if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)  # crisp text on high-DPI screens
        except Exception:
            pass
    App().mainloop()
