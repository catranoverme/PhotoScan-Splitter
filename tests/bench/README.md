# Benchmarks

The numbers and charts on the [project write-up](https://brownbreadwine.me/projects/photoscan-splitter/)
come from these two scripts. Everything runs on synthetic scans from `tests/make_synthetic.py`,
so the true position, tilt and date of every print is known.

```bash
pip install matplotlib                     # only needed for figures.py
python tests/bench/bench.py all            # about 9 minutes on 2 cores; or pick parts:
python tests/bench/bench.py detect date    # detect | date | white | timing | gap
python tests/bench/figures.py              # charts + pipeline-stage images -> tests/bench/figures/
```

| Part | What it measures |
|---|---|
| `detect` | 90 random layouts (3 seeds × 30), 2–4 prints each, tilt ±8°, gaps 1–10 mm, half with white borders. Print count, centre error, tilt error, crop area. |
| `date` | 200 random prints, three imprint styles (`'YY M D`, `M D 'YY`, `D M 'YY`), three sizes, 300/600 dpi, random rotation. Run once on auto and once with the style set. |
| `white` | Prints whose picture fades to white at the paper edge, at four edge-shadow strengths, with the edge recovery (`_extend_white_sides`) switched on and off. |
| `timing` | One well-spaced 3-print scan at 300 and 600 dpi: find prints, read dates, write JPEGs. |
| `gap` | Two level 6×4 prints at gaps from 0.25 to 7 mm: how close they can sit before they merge. |

`results/` holds the JSON from the run used for the write-up. Every random generator is seeded,
so a rerun gives the same detection and date numbers; timings depend on your machine.
