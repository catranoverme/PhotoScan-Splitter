# PhotoScan Splitter

Lay several old prints on a flatbed scanner, press **Space**, and get one straightened JPEG per print.
If a print has a film-camera date imprint (the orange `'98 5 23` in the corner), that date is read
and written into the photo's EXIF "Date taken", so Google Photos, Windows Photos, Lightroom and similar apps file it in the right year.

## First run (Windows)
1. Install Python 3.10 or newer from python.org (tick "Add python.exe to PATH").
2. Install the scanner's Epson driver (Epson Scan 2) so Windows sees the scanner.
3. Double-click **`Start PhotoScan.bat`**. The first run takes about a minute to set things up. After that it opens straight away.

Optional: `build_exe.bat` makes a standalone `PhotoScan.exe` you can copy to another PC.

## Workflow for hundreds of photos
1. Pick the **Save to** folder once.
2. Put 2–4 prints face down on the glass. Leave a small gap (about 5 mm) between them and a little space from the edges. They don't need to be straight.
3. Close the lid and press **Space** (or click SCAN).
4. The app scans, splits, dates, saves, beeps, and shows thumbnails. Swap in the next prints and press Space again.
5. If a split looks wrong, click **Undo last batch**, nudge the prints apart, and scan again.

**Tip for very pale prints (snow scenes, white walls, faded prints):** the app handles white areas that
touch the edge of a print (see below), but if a print's white is truly identical to the lid's, nothing can see
where the paper ends. For those, lay a sheet of black paper or card over the prints before closing the lid.
The app adapts to a dark background automatically.

Click a thumbnail to rotate the saved file 90° (right-click rotates the other way). Landscape prints with a
date imprint are turned the right way up automatically.

## File names
| Name | Meaning |
|---|---|
| `1998-05-23_00012.jpg` | Date read from the imprint and written to EXIF |
| `CHECK_2003-12-07_00013.jpg` | An imprint was found but the reading is uncertain. The name holds the best guess; please check it. No imprint date is written to EXIF. |
| `1994_00014.jpg` | No imprint; your "Date for undated prints" was applied |
| `undated_00015.jpg` | No imprint and no batch date |

`scan_log.csv` in the output folder lists every file with what was read and how confident the reading was.

## Settings
- **Resolution**: 600 dpi is a good archive quality for prints (a 6×4" print comes out at about 3600×2400 px). Use 300 dpi if speed matters more.
- **Date imprint style**: if you know how your family's cameras printed the date, set it. That removes month/day ambiguity (for example, 3 5 '86 could be 3 May or 5 March).
- **Date for undated prints**: type `1994` or `1994-06` before scanning a pile from a known period.
- **Keep full scan too**: also saves the whole-bed image. Useful while getting started.

## Already have scans?
Use **Process PDF / image files…** in the app, or the command line:

```
.venv\Scripts\python process_folder.py "C:\Scans" "C:\Photos out" --order YMD --fallback 1995
```

## Tests and benchmarks
Synthetic scans with known answers live in `tests/`. `tests/bench/` reproduces every number and chart in the
[technical write-up](https://brownbreadwine.me/projects/photoscan-splitter/): see `tests/bench/README.md`.

## How it works
- `detector.py`: finds each print against the white lid using colour difference plus high-resolution edges (so white-bordered prints work). It splits touching prints at inward corners and visible seams, then straightens each print with a perspective warp.
  - **White content at the paper edge** (blown-out sky, snow): the first outline stops short where the picture fades into the lid's white. Each side is then checked line by line, parallel to the edge. Every line is averaged over the print's full width (~1,000 pixels), which makes tiny differences measurable: paper white vs lid white, and the finer grain of photo paper vs the lid. The side is moved out to where the lines match the lid, and pulled in if the box took in a strip of gap next to a neighbouring print.
- `datestamp.py`: finds thin, locally bright, warm strokes near a corner (that's what the imprint's light exposure looks like on film), de-slants them, and decodes each digit as a 7-segment character. If Tesseract is installed it is used as a fallback.
- `pipeline.py`: saves the JPEG (quality 95, EXIF `DateTimeOriginal` at 12:00 because imprints carry no time), sets the file date, and appends to the log.
- `scanner.py`: drives the scanner through Windows WIA at full bed size. No Epson window appears.
