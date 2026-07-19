# Ex2 — Bronchial Tree Segmentation

Segment the bronchial tree from chest CT using trachea-seeded region growing, label branches across axial slices, and score against bronchi ground truth.

**Code:** [`ex2/bronchial_segmentation/`](../ex2/bronchial_segmentation/)

## Problem

Airways are thin, branching, and intensity-similar to surrounding air. Starting from a trachea annotation, grow a connected airway mask, then assign consistent labels along the tree.

## Pipeline

```mermaid
flowchart TD
  CT[CT volume] --> Seed[Seeds from trachea GT]
  Seed --> RG[Region growing ~1 percent intensity tol.]
  RG --> Morph[Remove small objects / holes]
  Morph --> Binary[Binary bronchial mask]
  Binary --> Tree[Axial CC tree labeling]
  Binary --> Eval[Dice and VOD vs bronchi GT]
  Tree --> Labeled[Labeled tree NIfTI]
```

## Key modules

| Module | Role |
|--------|------|
| `segmentation_by_region_growing.py` | Trachea seeds + intensity region growing |
| `color_tree.py` | Primary axial connected-component labeling path (used by `main`) |
| `color_tree3.py` | Diameter / continuity label mapping helpers |
| `skeleton_tree_computation.py` | Thin wrapper around `color_tree3` helpers |
| `score_evaluator.py` | Dice + volume difference vs GT |
| `main.py` | Batch entrypoint over cases |

## Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| Seed method | `3x3x3 region growing` | Seed block inside trachea mask |
| Intensity tolerance | 1% relative | `\|I_n − I\| < 0.01 · \|I\|` |
| Connectivity | 26-neighbour | Region growing neighborhood |
| Cases | Case1–6, HardCase1/4/5 | See results table |

## Results (Dice / VOD)

Numeric metrics from local runs (prediction vs bronchi ground truth). Imaging volumes are **not** published.

| Case | Dice Overlap | VOD |
|------|-------------:|----:|
| Case1 | 0.902 | 0.126 |
| Case2 | 0.922 | 0.101 |
| Case3 | 0.902 | 0.138 |
| Case4 | 0.886 | 0.119 |
| Case5 | 0.906 | 0.071 |
| Case6 | 0.905 | 0.083 |
| HardCase1 | 0.922 | 0.135 |
| HardCase4 | 0.041 | 44.879 |
| HardCase5 | 0.900 | 0.175 |

Most cases reach Dice ≈ 0.89–0.92. **HardCase4** fails (near-zero Dice / large VOD), indicating a seed or intensity regime that does not grow a valid airway mask for that volume.

Raw JSON summaries also live under [`results/`](../results/).

## Run locally

```bash
cd ex2/bronchial_segmentation
python main.py
```

Optional: set `MIP_DATA_DIR` to your CT/GT root. See the [repository README](../README.md) for the expected folder layout.

## Notes

Experimental skeletonization prototypes (`skeleton_tree_computation2/3` from the course workspace) are omitted from this public tree; `main` uses the `color_tree` labeling path.
