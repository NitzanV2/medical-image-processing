"""Find an optimal upper HU threshold for lung segmentation via connectivity."""

import logging

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nibabel.filebasedimages import FileBasedImage
from scipy.ndimage import label
from skimage.morphology import binary_closing, remove_small_objects

from segmentation_by_th import segmentation_by_th
from segmentation_cleaning import post_process_segmentation

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def calculate_connected_components(seg_data):
    """Label connected components and return ``(labeled_array, count)``."""
    labeled_array, num_features = label(seg_data)
    return labeled_array, num_features


def lungs_th_finder(nifti_file: FileBasedImage, ground_truth_dir: str = "../data/GroundTruths") -> int:
    """
    Sweep upper thresholds, pick the connectivity minimum, and post-process.

    For each ``i_max`` in ``[-900, -400)`` (step 20), segments with
    ``i_min=-1200``, counts 3D connected components, plots the curve, then
    post-processes the optimal mask and saves the final lungs segmentation.

    :param nifti_file: Loaded CT NIfTI image.
    :param ground_truth_dir: Directory containing ``{Case}_lungs_segmentation.nii.gz``.
    :return: Optimal ``i_max``, or ``0`` on failure.
    """
    try:
        data = nifti_file.get_fdata()

        i_max_values = np.arange(-900, -399, 20)
        connectivity_counts = []
        filename = nifti_file.get_filename().replace("\\", "/")
        output_name = filename.split("/")[-1].split(".")[0]
        case_name = filename.split("/")[-1].split("_")[0]
        output_dir = f"./Results/{case_name}"

        for i_max in i_max_values:
            result = segmentation_by_th(nifti_file, -1200, i_max)
            if result == 0:
                logger.error("Segmentation failed for i_max = %s", i_max)
                continue

            seg_data = nib.load(
                f"{output_dir}/{output_name}_seg_{-1200}_{i_max}.nii.gz"
            ).get_fdata()
            _, num_features = calculate_connected_components(seg_data)
            connectivity_counts.append(num_features)
            logger.info(
                "Threshold %s, Connectivity Components: %s", i_max, num_features
            )

        print(f"Plotting results for {output_name}")
        plt.figure()
        plt.plot(i_max_values, connectivity_counts, marker="o")
        plt.xlabel("i_max")
        plt.ylabel("Number of Connectivity Components")
        plt.title("Number of Connectivity Components vs. i_max")
        plt.grid(True)
        plt.savefig(f"{output_name}_ConnectivityComponentsPlot.png")
        plt.show()

        min_index = np.argmin(connectivity_counts)
        optimal_i_max = i_max_values[min_index]

        ground_truth = f"{ground_truth_dir}/{case_name}_lungs_segmentation.nii.gz"
        seg_data = nib.load(
            f"{output_dir}/{output_name}_seg_-1200_{optimal_i_max}.nii.gz"
        ).get_fdata()
        print(
            f"Performing post-processing on {output_name}, optimal_i_max: {optimal_i_max}"
        )
        seg_data_cleaned = remove_small_objects(seg_data.astype(bool), min_size=64)
        seg_data_cleaned = binary_closing(
            seg_data_cleaned, footprint=np.ones((3, 3, 3))
        )
        seg_data_cleaned = post_process_segmentation(
            data,
            seg_data_cleaned,
            output_dir,
            nifti_file,
            ground_truth,
            case_name,
        )
        print(f"Segmentation for {optimal_i_max} is done")

        seg_img_cleaned = nib.Nifti1Image(
            seg_data_cleaned.astype(np.uint8), nifti_file.affine, nifti_file.header
        )
        output_file = f"{output_dir}_LungsSegmentation_imax_{optimal_i_max}.nii.gz"
        nib.save(seg_img_cleaned, output_file)
        print(f"Saved to {output_dir}")

        return int(optimal_i_max)

    except Exception as e:
        logger.exception(
            "Error occurred in lungs_th_finder: %r",
            e,
            extra={"nifti_file_path": nifti_file},
        )
        return 0
