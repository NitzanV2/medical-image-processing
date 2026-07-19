# Medical Image Processing

Course portfolio covering classical CT segmentation pipelines—from intensity thresholding for lungs to region growing and axial labeling for the bronchial tree.

## Exercises

- **[Ex1 — Lung Segmentation by Threshold](ex1-lung-segmentation.md)**  
  Sweep upper HU bounds, select a connectivity minimum, then morphologically clean and score against lung ground truth (Dice / VOD).

- **[Ex2 — Bronchial Tree Segmentation](ex2-bronchial-tree.md)**  
  Seed region growing from trachea annotations, label airway branches across axial slices, and evaluate Dice / VOD on nine cases.

## Repository layout

```text
ex1/segmentation_by_threshold/   # Threshold pipeline
ex2/bronchial_segmentation/      # Region growing + tree labeling
docs/                            # This site (Docsify)
results/                         # Numeric score summaries
```

## Data policy

Raw CT volumes and ground-truth NIfTI are **not published**. Metrics tables and method write-ups are safe to share; imaging data stays local / course-private.

## How this site is published

GitHub Pages serves the `/docs` folder. Docsify turns Markdown into a static documentation UI with no build step.
