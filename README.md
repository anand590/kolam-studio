# Kolam Studio

A local Kolam archive and editor. The original home, gallery, drawing,
image upload, and editor remain the user-facing workflows. The editor has a
visible, responsive canvas, bounded grid inputs, more reliable snapping,
and corrected undo/redo capture. The image upload recognizes candidate dots
and estimates grid orientation before producing a visual contour drawing.

## Run

On this Windows checkout, double-click `run_project.cmd`, then open
`http://127.0.0.1:5057/`. For a fresh environment:

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
$env:FLASK_APP = 'app:app'
.venv\Scripts\python -m flask run --host 127.0.0.1 --port 5057 --no-debug
```

Docker: `docker build -t kolam-studio .` then
`docker run --rm -p 8000:8000 kolam-studio`.

## Supported geometry

The generator models each dot as a cell. It joins adjacent cells into groups
while preserving a forest graph, traces each group's boundary, then moves
boundaries inward to keep separate loops apart. Validation checks grid dots,
closed paths, crossing or overlapping strokes, enclosure of each dot exactly
once, and requested reflection or half-turn symmetry. It supports 2–16 rows
and columns. Single-loop designs use one enclosing path with inward ornaments.
Generated paths are
orthogonal and are **Sikku-inspired**, not a claim of traditional authenticity.

The separate generation page has been removed. The geometry API remains
available for programmatic use: `POST /api/generate` accepts
`{rows, cols, symmetry, complexity, loops, seed}`.
`POST /api/analyze` validates this supported design family.
`POST /api/reconstruct` suggests mirrored missing segments when a design
declares symmetry; suggestions require review and are not automatically joined
into a valid loop. `POST /api/export/{svg,png,pdf}` exports valid designs.

Image upload uses adaptive thresholding and connected components to find
candidate dots, estimates grid orientation from dot spacing, and uses contours
to make a visual path approximation. It does
not infer a reliable Kolam type, topology, loop count, or calibrated confidence
from photographs. Those fields are explicitly left unverified. Perspective
distortion, complex shadows, occlusions, and incomplete drawings remain open
recognition problems.

## Tests and benchmark

```powershell
.venv\Scripts\python -m unittest discover -s tests -v
.venv\Scripts\python benchmark.py --samples 50
```

The benchmark measures supported-rule validity, duplicate fingerprints, and
timing on synthetic local inputs. It does **not** measure real-world dot F1,
classification accuracy, or calibrated confidence. Record CPU, memory, OS,
dataset version, and independent ground truth before comparing with targets.

On this workstation (13th Gen Intel Core i7-13650HX, Windows 11, 20 logical
processors), a 50-sample 7×7 run measured generation p50 55.14 ms, p95
69.18 ms; synthetic 720×720 dot-image recognition p50 52.65 ms, p95
66.8 ms. All 50 generated designs passed the supported validator and had
distinct fingerprints. This is a local self-test, not an independent accuracy
benchmark.

## Dataset

`python dataset_tools.py --output dataset --samples 80` creates locally
generated PNGs with dot centers, grid size, symmetry, loop count, provenance,
and a manifest. Each design fingerprint and its augmented variant stay in one
split, preventing near-duplicate leakage. The manifest labels the generated
images `private-local-use`; it grants no rights over traditional artists'
work or outside images. Real photographs need explicit permission, regional
and artist attribution, reviewed annotations, balanced class sampling, and
an independent held-out test set before training or accuracy claims.

## Production gaps

This remains a local prototype. Archive write/delete APIs are local-only by
default; set `KOLAM_WRITE_TOKEN` and send `X-Kolam-Write-Token` for remote API
writes. This is not a complete user authentication system. Do not expose the
server publicly until user accounts, CSRF protection, persistent storage, content review,
and operational monitoring are added. AR floor detection, a bilingual archive,
trained Kolam type classification, robust perspective correction, and an
advanced layered canvas are not implemented. No 95% accuracy claim is made.
