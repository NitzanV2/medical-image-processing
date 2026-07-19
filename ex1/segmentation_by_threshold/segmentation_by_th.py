"""Intensity threshold segmentation of NIfTI CT volumes."""

import os

import nibabel as nib
import numpy as np
from nibabel.filebasedimages import FileBasedImage


def segmentation_by_th(nifti_file: FileBasedImage, i_min: int, i_max: int) -> int:
    """
    Segment a CT volume by keeping voxels with HU in ``[i_min, i_max]``.

    Saves the binary mask next to other case results under ``./Results/<case>/``.

    :param nifti_file: Loaded CT NIfTI image.
    :param i_min: Lower HU threshold (inclusive).
    :param i_max: Upper HU threshold (inclusive).
    :return: ``1`` on success, ``0`` on failure.
    """
    try:
        print(f"attempting to segment using: i_min: {i_min}, i_max: {i_max}")

        data = nifti_file.get_fdata()

        seg_data = np.zeros_like(data)
        seg_data[(data >= i_min) & (data <= i_max)] = 1

        seg_img = nib.Nifti1Image(seg_data, nifti_file.affine, nifti_file.header)

        filename = nifti_file.get_filename().replace("\\", "/")
        output_name = filename.split("/")[-1].split(".")[0]
        case_name = filename.split("/")[-1].split("_")[0]
        output_dir = f"./Results/{case_name}"
        output_file = f"{output_dir}/{output_name}_seg_{i_min}_{i_max}.nii.gz"

        os.makedirs(output_dir, exist_ok=True)
        nib.save(seg_img, output_file)

        return 1
    except Exception as e:
        print(f"Error: {e}")
        print(
            f"Parameters used - nifti_file: {nifti_file}, i_min: {i_min}, i_max: {i_max}"
        )
        return 0
