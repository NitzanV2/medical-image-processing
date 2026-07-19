"""
Exercise 1 entry point: lung segmentation by adaptive intensity thresholding.

Expected local data layout (not shipped with this repo)::

    data/
      Case1_CT.nii.gz
      GroundTruths/
        Case1_lungs_segmentation.nii.gz
"""

from load_nifti import load_nifti_file
from lungs_th_finder import lungs_th_finder

# User-supplied CT path (place course data under ./data/)
DEFAULT_CT_PATH = "../data/Case1_CT.nii.gz"
DEFAULT_GT_DIR = "../data/GroundTruths"


def main(nifti_file_path: str = DEFAULT_CT_PATH, ground_truth_dir: str = DEFAULT_GT_DIR):
    """Run lung threshold finding and post-processing for one CT case."""
    nifti_file = load_nifti_file(nifti_file_path)
    lungs_th_finder(nifti_file, ground_truth_dir=ground_truth_dir)
    print("Finished Segmenting Successfully")


if __name__ == "__main__":
    main()
