# Medical Image Processing

Portfolio repository for a Medical Image Processing course: **lung threshold segmentation** (Ex1) and **bronchial-tree region growing & labeling** (Ex2).

**Documentation site:** after enabling GitHub Pages (branch `main` → `/docs`), the site will be at:

`https://<your-username>.github.io/medical-image-processing/`

(Replace with your GitHub username and repository name.)

## Contents

| Path | Description |
|------|-------------|
| [`ex1/segmentation_by_threshold/`](ex1/segmentation_by_threshold/) | Adaptive HU thresholding + morphological cleanup for lungs |
| [`ex2/bronchial_segmentation/`](ex2/bronchial_segmentation/) | Trachea-seeded region growing, tree labeling, Dice/VOD |
| [`docs/`](docs/) | Docsify write-ups (GitHub Pages source) |
| [`results/`](results/) | Lightweight numeric score summaries only |

## Privacy

**Patient CT volumes and ground-truth NIfTI are not included.** Place your own anonymized course data locally under `data/` (see below). Large `*.nii.gz` files are gitignored.

## Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### Expected data layout

```text
data/
  Case1_CT.nii.gz
  GroundTruths/
    Case1_lungs_segmentation.nii.gz      # Ex1
    Case1_CT_trachea.nii.gz              # Ex2
    Case1_CT_bronchia_gt.nii.gz          # Ex2
```

## Run

```bash
# Ex1 — lung segmentation
cd ex1/segmentation_by_threshold
python main.py

# Ex2 — bronchial segmentation
cd ../../ex2/bronchial_segmentation
python main.py
```

Optional Ex2 env var for the data root (default `../data`):

```bash
set MIP_DATA_DIR=C:\path\to\your\data
python main.py
```

## GitHub Pages

1. Push this repository to GitHub.
2. Settings → Pages → Source: **Deploy from a branch**.
3. Branch: `main`, folder: `/docs`.
4. Open the published URL (Docsify loads from `docs/index.html`).

## License

Course exercise code for portfolio presentation. Imaging data remains with the course provider and is not redistributed here.
