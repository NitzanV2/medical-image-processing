"""Evaluate binary segmentations against ground truth (Dice and VOD)."""

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def dice_coefficient(predicted_segmentation, ground_truth_segmentation):
    """
    Compute the Dice coefficient between a prediction and ground truth.

    :param predicted_segmentation: Predicted binary mask or NIfTI image.
    :param ground_truth_segmentation: Ground-truth binary mask or NIfTI image.
    :return: Dice score in ``[0, 1]``.
    """
    if isinstance(ground_truth_segmentation, nib.Nifti1Image):
        ground_truth_segmentation = ground_truth_segmentation.get_fdata()

    predicted_segmentation = np.asarray(predicted_segmentation, dtype=bool)
    ground_truth_segmentation = np.asarray(ground_truth_segmentation, dtype=bool)

    intersection = np.sum(predicted_segmentation & ground_truth_segmentation)
    sum_pred_gt = np.sum(predicted_segmentation) + np.sum(ground_truth_segmentation)
    return (2 * intersection) / sum_pred_gt if sum_pred_gt != 0 else 1.0


def volume_overlap_difference(predicted_segmentation, ground_truth_segmentation):
    """
    Compute Volume Overlap Difference (VOD) = ``1 - IoU``.

    :param predicted_segmentation: Predicted binary mask or NIfTI image.
    :param ground_truth_segmentation: Ground-truth binary mask or NIfTI image.
    :return: VOD score (lower is better).
    """
    if isinstance(ground_truth_segmentation, nib.Nifti1Image):
        ground_truth_segmentation = ground_truth_segmentation.get_fdata()

    predicted_segmentation = np.asarray(predicted_segmentation, dtype=bool)
    ground_truth_segmentation = np.asarray(ground_truth_segmentation, dtype=bool)

    volume_pred = np.sum(predicted_segmentation)
    volume_gt = np.sum(ground_truth_segmentation)
    intersection = np.sum(predicted_segmentation & ground_truth_segmentation)
    union = volume_pred + volume_gt - intersection
    return 1 - (intersection / union) if union != 0 else 0.0


def evaluate_segmentation(predicted_segmentation, ground_truth_segmentation):
    """
    Evaluate a segmentation with Dice and VOD.

    :param predicted_segmentation: Predicted binary mask.
    :param ground_truth_segmentation: Ground-truth mask or path/NIfTI.
    :return: ``(dice, vod)`` tuple.
    """
    dice = dice_coefficient(predicted_segmentation, ground_truth_segmentation)
    vod = volume_overlap_difference(predicted_segmentation, ground_truth_segmentation)
    return dice, vod


def visualize_loss_functions(dice_scores, vod_scores, output_dir, case_name):
    """
    Plot Dice and VOD across post-processing steps and save a PNG.

    :param dice_scores: Dice values per step.
    :param vod_scores: VOD values per step.
    :param output_dir: Directory for the output figure.
    :param case_name: Case identifier used in the filename.
    """
    steps = ["Step 1", "Step 2", "Step 3", "Step 4"]

    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(steps, dice_scores, "bo-", label="Dice Coefficient")
    plt.xlabel("Post-Processing Steps")
    plt.ylabel("Dice Coefficient")
    plt.title("Dice Coefficient by Post-Processing Steps")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(steps, vod_scores, "ro-", label="VOD")
    plt.xlabel("Post-Processing Steps")
    plt.ylabel("VOD")
    plt.title("Volume Overlap Difference (VOD) by Post-Processing Steps")
    plt.legend()

    plt.tight_layout()
    plt.savefig(f"{output_dir}/{case_name}_loss_functions_plot.png")
    plt.show()
