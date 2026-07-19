"""Morphological post-processing pipeline for lung segmentations."""

import os

import nibabel as nib
import numpy as np
from scipy.ndimage import label
from skimage.morphology import ball, binary_closing, remove_small_objects

from air_removal import remove_air_from_segmentation
from segmentation_evaluation import evaluate_segmentation, visualize_loss_functions


def remove_noise(segmentation, min_size=500):
    """Remove small connected components below ``min_size`` voxels."""
    return remove_small_objects(segmentation.astype(bool), min_size=min_size)


def fill_holes(segmentation, ball_size=3):
    """Close small holes using a 3D ball structuring element."""
    return binary_closing(segmentation, footprint=ball(ball_size))


def retain_largest_component(segmentation):
    """Keep only the largest connected component in a binary mask."""
    labeled_segmentation, _ = label(segmentation)
    largest_component = (
        labeled_segmentation
        == np.argmax(np.bincount(labeled_segmentation.flat)[1:]) + 1
    )
    return largest_component


def save_segmentation(segmentation, filename, original_nifti):
    """Save a binary segmentation as a NIfTI using the original affine/header."""
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    seg_img = nib.Nifti1Image(
        segmentation.astype(np.uint8), original_nifti.affine, original_nifti.header
    )
    nib.save(seg_img, filename)


def post_process_segmentation(
    original_image,
    segmentation,
    output_dir,
    original_nifti,
    ground_truth,
    case_name,
):
    """
    Apply air removal, hole filling, denoising, and largest-component selection.

    Evaluates Dice/VOD after each step and writes intermediate masks plus a
    metrics plot under ``output_dir``.

    :param original_image: Original CT HU volume.
    :param segmentation: Initial binary mask.
    :param output_dir: Directory for intermediate results and plots.
    :param original_nifti: Source NIfTI (for affine/header).
    :param ground_truth: Path or image for evaluation.
    :param case_name: Case id used in output filenames.
    :return: Final cleaned binary segmentation.
    """
    dice_scores = []
    vod_scores = []

    def evaluate_and_save(seg, step_name):
        dice, vod = evaluate_segmentation(seg, ground_truth)
        dice_scores.append(dice)
        vod_scores.append(vod)
        save_segmentation(
            seg, os.path.join(output_dir, f"{step_name}.nii.gz"), original_nifti
        )

    air_removed = remove_air_from_segmentation(original_image, segmentation)
    evaluate_and_save(air_removed, "step1_remove_background_air")

    filled = fill_holes(air_removed)
    evaluate_and_save(filled, "step2_fill_holes")

    cleaned = remove_noise(filled)
    evaluate_and_save(cleaned, "step3_remove_noise")

    largest = retain_largest_component(cleaned)
    evaluate_and_save(largest, "step4_retain_largest_component")

    visualize_loss_functions(dice_scores, vod_scores, output_dir, case_name)
    return largest
