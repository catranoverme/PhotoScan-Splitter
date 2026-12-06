"""
Trigger a flatbed scan directly through Windows Image Acquisition (WIA), no Epson UI.
Works with any scanner that has a WIA driver (the Epson Perfection V39 II does).
"""
from __future__ import annotations

import os
import sys
import tempfile

import cv2
import numpy as np

WIA_DEVICE_SCANNER = 1
FMT_BMP = "{B96B3CAB-0728-11D3-9D7B-0000F81EF32E}"

# WIA property IDs
P_INTENT, P_HRES, P_VRES, P_XPOS, P_YPOS, P_XEXT, P_YEXT = 6146, 6147, 6148, 6149, 6150, 6151, 6152
P_DATATYPE, P_DEPTH, P_BRIGHT, P_CONTRAST = 4103, 4104, 6154, 6155
INTENT_COLOR = 1

FRIENDLY = {
    0x80210006: "The scanner is busy. Wait a moment and try again.",
    0x80210005: "The scanner is offline. Check the USB cable and that it's switched on.",
    0x80210015: "No scanner found. Check the USB cable and that the Epson driver is installed.",
    0x8021000A: "The scanner lid seems to be open, or the scanner needs attention.",
    0x80210064: "The scan was cancelled.",
}


class ScannerError(Exception):
    pass


def _com():
    if sys.platform != "win32":
        raise ScannerError("Scanning needs Windows (WIA). You can still process image/PDF files.")
    try:
        import pythoncom
        import win32com.client
    except ImportError as e:
        raise ScannerError("pywin32 is not installed (pip install pywin32).") from e
    pythoncom.CoInitialize()
    return win32com.client


def _prop(props, pid):
    for p in props:
        if p.PropertyID == pid:
            return p
    return None


def _set(props, pid, value):
    p = _prop(props, pid)
    if p is None:
        return False
    try:
        p.Value = value
        return True
    except Exception:
        return False


def list_scanners() -> list[tuple[str, str]]:
    """[(device_id, name), ...]"""
    wc = _com()
    dm = wc.Dispatch("WIA.DeviceManager")
    out = []
    for i in range(1, dm.DeviceInfos.Count + 1):
        info = dm.DeviceInfos.Item(i)
        if info.Type == WIA_DEVICE_SCANNER:
            name = _prop(info.Properties, 7)  # WIA_DIP_DEV_NAME
            out.append((info.DeviceID, name.Value if name else info.DeviceID))
    return out


def supported_resolutions(device_id: str) -> list[int]:
    wc = _com()
    item = _connect(wc, device_id)
    p = _prop(item.Properties, P_HRES)
    vals = []
    try:
        if p.SubType == 2:  # list
            vals = [int(v) for v in p.SubTypeValues]
        elif p.SubType == 1:  # range
            vals = [v for v in (150, 200, 300, 400, 600, 1200) if p.SubTypeMin <= v <= p.SubTypeMax]
    except Exception:
        pass
    return vals or [300, 600]


def _connect(wc, device_id):
    dm = wc.Dispatch("WIA.DeviceManager")
    for i in range(1, dm.DeviceInfos.Count + 1):
        info = dm.DeviceInfos.Item(i)
        if info.DeviceID == device_id:
            dev = info.Connect()
            return dev.Items.Item(1)
    raise ScannerError("Scanner not found. Is it plugged in and switched on?")


def scan(device_id: str, dpi: int = 600) -> np.ndarray:
    """Scan the whole glass in colour and return a BGR image."""
    wc = _com()
    try:
        item = _connect(wc, device_id)
        props = item.Properties
        _set(props, P_INTENT, INTENT_COLOR)      # must be first: it resets the others
        _set(props, P_DATATYPE, 3)
        _set(props, P_DEPTH, 24)
        _set(props, P_HRES, dpi)
        _set(props, P_VRES, dpi)
        _set(props, P_XPOS, 0)
        _set(props, P_YPOS, 0)
        for pid in (P_XEXT, P_YEXT):              # full bed at this resolution
            p = _prop(props, pid)
            if p is not None:
                try:
                    p.Value = p.SubTypeMax
                except Exception:
                    pass
        img = item.Transfer(FMT_BMP)
        tmp = os.path.join(tempfile.gettempdir(), f"photoscan_{os.getpid()}.bmp")
        if os.path.exists(tmp):
            os.remove(tmp)
        img.SaveFile(tmp)   # avoids pushing ~100 MB through COM in memory
    except ScannerError:
        raise
    except Exception as e:  # pywintypes.com_error
        code = None
        try:
            code = e.excepinfo[5] & 0xFFFFFFFF if e.excepinfo else e.hresult & 0xFFFFFFFF
        except Exception:
            pass
        msg = FRIENDLY.get(code) if code else None
        raise ScannerError(msg or f"Scanner error: {e}") from e

    try:
        arr = cv2.imdecode(np.fromfile(tmp, np.uint8), cv2.IMREAD_COLOR)
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass
    if arr is None:
        raise ScannerError("The scanner returned an image that couldn't be read.")
    return arr
