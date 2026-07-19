"""Dice overlap and volume-difference metrics for bronchial segmentations."""

import json
import os

import nibabel as nib
import numpy as np


def load_nifti_file(filepath):
    """Load a NIfTI volume and return ``(data, affine)``."""
    print(f"Loading NIFTI data from {filepath}")
    nifti_img = nib.load(filepath)
    data = nifti_img.get_fdata()
    print("NIFTI data loaded successfully")
    return data, nifti_img.affine


def save_metrics_to_json(dice_overlap, vod, output_path, case_name):
    """
    Save Dice and VOD metrics to a JSON text file.

    :param dice_overlap: Dice coefficient.
    :param vod: Volume overlap difference.
    :param output_path: Destination path.
    :param case_name: Case identifier.
    """
    metrics = {
        "Case Name": case_name,
        "Dice Overlap": dice_overlap,
        "VOD": vod,
    }

    with open(output_path, "w", encoding="utf-8") as json_file:
        json.dump(metrics, json_file)

    print(f"Metrics saved to {output_path}")


def evaluate_segmentation(binary_segmentation_path, ground_truth_segmentation_path, output_path):
    """
    Compare a predicted bronchial mask to ground truth.

    Dice = ``2|P∩G| / (|P|+|G|)``.
    VOD = ``||P| - |G|| / |G|``.

    :param binary_segmentation_path: Path to predicted binary NIfTI.
    :param ground_truth_segmentation_path: Path to bronchi GT NIfTI.
    :param output_path: Path for the metrics JSON file.
    :return: ``(dice_overlap, vod)``.
    """
    case_name = os.path.basename(output_path).split("_")[0]

    binary_segmentation, _ = load_nifti_file(binary_segmentation_path)
    ground_truth_segmentation, _ = load_nifti_file(ground_truth_segmentation_path)

    binary_segmentation = np.array(binary_segmentation > 0, dtype=int)
    ground_truth_segmentation = np.array(ground_truth_segmentation > 0, dtype=int)

    intersection = np.sum(binary_segmentation * ground_truth_segmentation)
    dice_overlap = (2.0 * intersection) / (
        np.sum(binary_segmentation) + np.sum(ground_truth_segmentation)
    )

    binary_volume = np.sum(binary_segmentation)
    ground_truth_volume = np.sum(ground_truth_segmentation)
    vod = abs(binary_volume - ground_truth_volume) / ground_truth_volume

    print(f"Dice Overlap: {dice_overlap:.4f}")
    print(f"Volume Overlap Difference (VOD): {vod:.4f}")

    save_metrics_to_json(dice_overlap, vod, output_path, case_name)
    return dice_overlap, vod
