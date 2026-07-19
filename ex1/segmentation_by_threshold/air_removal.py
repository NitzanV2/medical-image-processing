"""Remove exterior / edge-connected air from a lung segmentation mask."""

import numpy as np
from scipy.ndimage import label


def _extract_edge_slices(image: np.ndarray) -> list:
    """Extract sample edge strips from the 3D volume faces."""
    return [
        image[0, 0, :],
        image[-1, 0, :],
        image[:, 0, 0],
        image[:, 0, -1],
        image[0, -1, :],
        image[-1, -1, :],
        image[:, -1, 0],
        image[:, -1, -1],
    ]


def _identify_air_edge_pixels(cc_image: np.ndarray, air_mask: np.ndarray) -> set:
    """Return connected-component IDs that touch image edges and air HU."""
    edge_slices = _extract_edge_slices(cc_image)
    cc_edge_pixels = np.concatenate([edge.flatten() for edge in edge_slices])

    air_mask_slices = _extract_edge_slices(air_mask)
    air_mask_edges = np.concatenate([mask.flatten() for mask in air_mask_slices])

    air_edge_pixel_values = cc_edge_pixels[air_mask_edges == 1]
    return set(air_edge_pixel_values)


def _find_edge_to_edge_components(cc_image: np.ndarray) -> set:
    """Return component IDs that span opposite faces of the volume."""
    top_face_pixels = set(cc_image[:, 0, :].flatten())
    bottom_face_pixels = set(cc_image[:, -1, :].flatten())

    left_face_pixels = set(cc_image[0, :, :].flatten())
    right_face_pixels = set(cc_image[-1, :, :].flatten())

    front_face_pixels = set(cc_image[:, :, 0].flatten())
    back_face_pixels = set(cc_image[:, :, -1].flatten())

    top_to_bottom = top_face_pixels.intersection(bottom_face_pixels)
    left_to_right = left_face_pixels.intersection(right_face_pixels)
    front_to_back = front_face_pixels.intersection(back_face_pixels)

    return top_to_bottom.union(left_to_right).union(front_to_back)


def _generate_air_mask(image: np.ndarray) -> np.ndarray:
    """Binary mask of typical air HU values."""
    air_mask = np.zeros_like(image, dtype=np.uint8)
    air_mask[(image >= -1000) & (image <= -300)] = 1
    return air_mask


def _remove_components_from_segmentation(
    segmentation: np.ndarray,
    labeled_segmentation: np.ndarray,
    components_to_remove: set,
) -> np.ndarray:
    """Zero-out listed connected-component IDs from the segmentation."""
    for component_id in components_to_remove:
        mask = labeled_segmentation == component_id
        segmentation[mask] = 0
    return segmentation


def remove_air_from_segmentation(
    original_image: np.ndarray, segmentation: np.ndarray
) -> np.ndarray:
    """
    Remove exterior air from a thresholded lung mask.

    Drops components that both look like air (HU range) on volume edges and
    components that connect opposite faces (typical scanner air / background).

    :param original_image: Original CT HU volume.
    :param segmentation: Binary lung candidate mask.
    :return: Cleaned binary segmentation.
    """
    air_mask = _generate_air_mask(original_image)
    labeled_segmentation, _ = label(segmentation)

    air_edge_components = _identify_air_edge_pixels(labeled_segmentation, air_mask)
    edge_to_edge_components = _find_edge_to_edge_components(labeled_segmentation)
    components_to_remove = air_edge_components.union(edge_to_edge_components)

    return _remove_components_from_segmentation(
        segmentation, labeled_segmentation, components_to_remove
    )
