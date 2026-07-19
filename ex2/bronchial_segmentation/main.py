"""
Exercise 2 entry point: bronchial segmentation and tree labeling.

Expected local data layout (not shipped with this repo)::

    data/
      Case1_CT.nii.gz
      GroundTruths/
        Case1_CT_trachea.nii.gz
        Case1_CT_bronchia_gt.nii.gz
"""

import os

from color_tree import compute_bronchial_skeleton_tree
from score_evaluator import evaluate_segmentation
from segmentation_by_region_growing import segmentation_by_region_growing

CASES = [
    "Case1",
    "Case2",
    "Case3",
    "Case4",
    "Case5",
    "Case6",
    "HardCase1",
    "HardCase4",
    "HardCase5",
]

DATA_DIR = os.environ.get("MIP_DATA_DIR", "../data")
GT_DIR = os.path.join(DATA_DIR, "GroundTruths")
RESULTS_DIR = "./Results"


def main(cases=None, run_segmentation=True, run_tree=True, run_eval=True):
    """
    Process CT cases: region growing, tree labeling, and Dice/VOD evaluation.

    :param cases: Iterable of case names; defaults to ``CASES``.
    :param run_segmentation: Whether to run region growing.
    :param run_tree: Whether to run axial CC tree labeling.
    :param run_eval: Whether to score against bronchi GT.
    """
    if cases is None:
        cases = CASES

    os.makedirs(RESULTS_DIR, exist_ok=True)

    for case in cases:
        nifti_image_path = os.path.join(DATA_DIR, f"{case}_CT.nii.gz")
        nifti_trachea_segmentation_path = os.path.join(
            GT_DIR, f"{case}_CT_trachea.nii.gz"
        )
        gt_segmentation = os.path.join(GT_DIR, f"{case}_CT_bronchia_gt.nii.gz")
        binary_segmentation_path = os.path.join(
            RESULTS_DIR, f"{case}_CTbronchial_seg_.nii.gz"
        )
        # region-growing saver uses basename replace; normalize expected path
        rg_output = os.path.join(
            RESULTS_DIR,
            os.path.basename(nifti_image_path).replace(".nii.gz", "bronchial_seg_.nii.gz"),
        )
        output_labeled_path = os.path.join(
            RESULTS_DIR, f"{case}_CT_labeled_segmentation.nii.gz"
        )
        output_scores_name = os.path.join(
            RESULTS_DIR, f"{case}_segmentation_scores.txt"
        )

        try:
            if run_segmentation:
                segmentation_by_region_growing(
                    nifti_image_path,
                    nifti_trachea_segmentation_path,
                    output_dir=RESULTS_DIR,
                )
                binary_segmentation_path = rg_output

            if run_tree:
                compute_bronchial_skeleton_tree(
                    binary_segmentation_path, output_labeled_path
                )

            if run_eval:
                evaluate_segmentation(
                    binary_segmentation_path, gt_segmentation, output_scores_name
                )

        except Exception as e:
            print(f"Error processing {case}: {e}")


if __name__ == "__main__":
    main()
