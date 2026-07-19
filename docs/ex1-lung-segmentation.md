# Ex1 — Lung Segmentation by Threshold

Binary lung segmentation from chest CT by sweeping intensity thresholds, selecting a connectivity-based optimum, and applying morphological post-processing.

**Code:** [`ex1/segmentation_by_threshold/`](../ex1/segmentation_by_threshold/)

## Problem

Isolate lung parenchyma in CT (HU). A single fixed threshold is brittle; instead we search an upper bound that yields a stable connected structure, then remove exterior air and small noise.

## Pipeline

```mermaid
flowchart TD
  CT[CT volume] --> Sweep[Threshold sweep i_min=-1200]
  Sweep --> CC[Count 3D connected components]
  CC --> Opt[Pick i_max at connectivity minimum]
  Opt --> Clean[Remove small objects + closing]
  Clean --> Post[Post-process steps]
  Post --> Air[1. Remove background air]
  Air --> Holes[2. Fill holes]
  Holes --> Noise[3. Remove noise]
  Noise --> Largest[4. Retain largest component]
  Largest --> Metrics[Dice and VOD vs GT]
```

## Key modules

| Module | Role |
|--------|------|
| `load_nifti.py` | Load CT NIfTI |
| `segmentation_by_th.py` | Binary mask for HU ∈ `[i_min, i_max]` |
| `lungs_th_finder.py` | Threshold sweep, connectivity plot, optimal `i_max` |
| `air_removal.py` | Drop edge / through-going air components |
| `segmentation_cleaning.py` | Morphological post-process + per-step scoring |
| `segmentation_evaluation.py` | Dice coefficient and VOD (`1 − IoU`) |
| `main.py` | Entrypoint |

## Parameters

| Parameter | Value | Notes |
|-----------|-------|-------|
| `i_min` | −1200 HU | Lower bind for air / lung |
| `i_max` sweep | −900 … −400, step 20 | Upper bind candidates |
| Optimum | `argmin` of component count | Connectivity heuristic |
| Noise size | 500 voxels (post step) | `remove_small_objects` |
| Closing ball | radius 3 | Hole filling |

## Evaluation

After each post-processing step the mask is compared to `{Case}_lungs_segmentation.nii.gz`:

- **Dice** — overlap quality (higher better)
- **VOD** — volume overlap difference = `1 − IoU` (lower better)

Figures such as the connectivity curve and per-step Dice/VOD plots are written at runtime (e.g. `*_ConnectivityComponentsPlot.png`, `*_loss_functions_plot.png`). Export copies into [`docs/assets/`](assets/) if you want them on the Pages site.

## Run locally

```bash
cd ex1/segmentation_by_threshold
python main.py
```

Place CT and lung GT under `data/` as described in the [repository README](../README.md).
