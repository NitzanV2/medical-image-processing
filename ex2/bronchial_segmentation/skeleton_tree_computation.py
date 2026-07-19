"""
Orchestrate bronchial tree labeling from a binary NIfTI segmentation.

Loads a bronchial mask, builds/filters a center-based label map via
``color_tree3``, and writes the labeled volume to disk.
"""

import numpy as np
import nibabel as nib
from color_tree3 import (build_label_mapping,
                         label_unprocessed_segmentation,
                         filter_and_reorder_labels)

MIN_SLICES = 3


def load_nifti_file(filepath):
    """Load a NIfTI volume and return ``(data, affine)``."""
    print(f"Loading NIFTI data from {filepath}")
    nifti_img = nib.load(filepath)
    data = nifti_img.get_fdata()
    print("NIFTI data loaded successfully")
    return data, nifti_img.affine

def compute_bronchial_skeleton_tree(segmentation_data, output_path):
    """
    Label bronchial branches in ``segmentation_data`` and save to ``output_path``.

    Returns 1 on success and 0 if an exception occurs.
    """
    try:
        trachea_data, affine = load_nifti_file(segmentation_data)

        # Call the build_label_mapping function with the segmentation data
        labels_mapping = build_label_mapping(trachea_data)

        #filter artifact labels
        filtered_labels = filter_and_reorder_labels(labels_mapping, 2)

        # Print the labels mapping for verification
        for label, attributes in filtered_labels.items():
            print(f"Label {label}: Slices {attributes['start_slice']} to {attributes['end_slice']},"
                  f" Center Avg: {attributes['center_avg']}, Diameter Avg: {attributes['diameter_avg']}")


        # Label the unprocessed segmentation based on the mapping
        labeled_segmentation = (
            label_unprocessed_segmentation(trachea_data, filtered_labels, affine, output_path))

        return 1

    except Exception as e:
        print(f"Error: {e}")
        return 0
