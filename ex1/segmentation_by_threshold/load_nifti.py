"""Load NIfTI volumes for the lung segmentation pipeline."""

import logging

import nibabel as nib
from nibabel.filebasedimages import FileBasedImage

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def load_nifti_file(path: str) -> FileBasedImage:
    """
    Load a NIfTI file from disk.

    :param path: Path to the NIfTI file (.nii or .nii.gz).
    :return: Loaded NIfTI image object.
    :raises Exception: If the file cannot be loaded.
    """
    try:
        return nib.load(path)
    except Exception as ex:
        logger.exception(
            "Could not load the NIfTI file from path = %s, error = %r",
            path,
            ex,
        )
        raise
