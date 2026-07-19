"""
Bronchial-tree segmentation via region growing from trachea seeds.

Seeds are sampled from a trachea ground-truth mask, then intensity-based
region growing expands into nearby airway voxels. Morphological cleanup
reduces small islands and holes before saving a binary NIfTI mask.
"""

import os

import nibabel as nib
import numpy as np
from skimage.morphology import remove_small_holes, remove_small_objects


def generate_random_seeds(segmentation_image: np.ndarray) -> tuple:
    """
    Sample a random seed voxel from a binary trachea mask.

    :param segmentation_image: Binary trachea segmentation.
    :return: ``(x, y, z)`` seed coordinates.
    """
    ones_indices = np.argwhere(segmentation_image == 1)
    print(f"Total seed candidates: {len(ones_indices)}")
    if ones_indices.size == 0:
        raise ValueError("No pixels with value 1 found in the segmentation image.")
    random_index = np.random.choice(len(ones_indices))
    res = [int(i) for i in ones_indices[random_index]]
    print(f"Chosen random seed: {res}")
    return res[0], res[1], res[2]


def validate_3by3_region_inside_segmentation(segmentation_image, x0, y0, z0):
    """Return True if the 3x3x3 neighborhood around the seed lies inside the mask."""
    for i in [-1, 0, 1]:
        for j in [-1, 0, 1]:
            for k in [-1, 0, 1]:
                if segmentation_image[x0 + i, y0 + j, z0 + k] != 1:
                    return False
    return True


def choose_3by3region_seeds(segmentation_image: np.ndarray) -> list:
    """
    Choose a 3x3x3 seed block fully contained in the trachea mask.

    :param segmentation_image: Binary trachea segmentation.
    :return: List of 27 seed coordinate tuples.
    """
    x0, y0, z0 = generate_random_seeds(segmentation_image)
    while not validate_3by3_region_inside_segmentation(segmentation_image, x0, y0, z0):
        x0, y0, z0 = generate_random_seeds(segmentation_image)
    seeds = [
        (int(x), int(y), int(z))
        for x in range(x0 - 1, x0 + 2)
        for y in range(y0 - 1, y0 + 2)
        for z in range(z0 - 1, z0 + 2)
    ]
    print(f"Chosen 3x3 region seeds: {seeds}")
    return seeds


def choose_best_seeds(segmentation_image, method="random_seed") -> list:
    """
    Choose seed points using ``random_seed`` or ``3x3x3 region growing``.

    :param segmentation_image: Binary trachea segmentation.
    :param method: Seeding strategy name.
    :return: List of seed coordinate tuples.
    """
    if method == "random_seed":
        seeds = [generate_random_seeds(segmentation_image)]
        print(f"Seeds chosen by random method: {seeds}")
        return seeds
    if method == "3x3x3 region growing":
        seeds = choose_3by3region_seeds(segmentation_image)
        print(f"Seeds chosen by 3x3x3 region growing method: {seeds}")
        return seeds
    return [(0, 0, 0)]


def region_growing(scan_data, seeds, threshold=0.01):
    """
    26-connected intensity region growing from seed voxels.

    A neighbor is accepted when
    ``|I(n) - I(curr)| < threshold * |I(curr)|``.

    :param scan_data: CT HU volume.
    :param seeds: Seed coordinate list.
    :param threshold: Relative intensity tolerance (default 1%).
    :return: Binary segmentation mask.
    """
    segmentation = np.zeros_like(scan_data, dtype=np.uint8)
    to_process = list(seeds)
    neighbors = [
        (dx, dy, dz)
        for dx in range(-1, 2)
        for dy in range(-1, 2)
        for dz in range(-1, 2)
        if (dx, dy, dz) != (0, 0, 0)
    ]

    def dynamic_threshold(value):
        return value * threshold

    print(f"Starting region growing with threshold {threshold} and {len(seeds)} seeds.")

    while to_process:
        x, y, z = to_process.pop()
        if segmentation[x, y, z] == 0:
            segmentation[x, y, z] = 1
            current_intensity = scan_data[x, y, z]
            for dx, dy, dz in neighbors:
                nx, ny, nz = x + dx, y + dy, z + dz
                if (
                    0 <= nx < scan_data.shape[0]
                    and 0 <= ny < scan_data.shape[1]
                    and 0 <= nz < scan_data.shape[2]
                    and segmentation[nx, ny, nz] == 0
                ):
                    neighbor_intensity = scan_data[nx, ny, nz]
                    if abs(current_intensity - neighbor_intensity) < abs(
                        dynamic_threshold(current_intensity)
                    ):
                        to_process.append((nx, ny, nz))

    print("Region growing completed.")
    return segmentation


def improve_by_morphological_operation(segmentation: np.ndarray) -> np.ndarray:
    """Remove small objects and fill small holes in a binary mask."""
    print("Starting morphological postprocessing.")
    segmented_image = remove_small_objects(segmentation > 0)
    segmented_image = remove_small_holes(segmented_image > 0)
    print("Morphological postprocessing completed.")
    return segmented_image.astype(np.uint8)


def segmentation_by_region_growing(nifti_image_path, nifti_trachea_segmentation_path, output_dir="./Results"):
    """
    Run trachea-seeded region growing and save a bronchial binary mask.

    :param nifti_image_path: Path to CT NIfTI.
    :param nifti_trachea_segmentation_path: Path to trachea GT NIfTI.
    :param output_dir: Directory for the output mask.
    :return: ``1`` on success, ``0`` on error.
    """
    try:
        print(f"Loading NIFTI image from {nifti_image_path}")
        nifti_image = nib.load(nifti_image_path)
        print(f"Loading NIFTI trachea segmentation from {nifti_trachea_segmentation_path}")
        nifti_trachea = nib.load(nifti_trachea_segmentation_path)

        scan_data = nifti_image.get_fdata()
        trachea_data = nifti_trachea.get_fdata()

        seed_type = "3x3x3 region growing"
        seeds = choose_best_seeds(trachea_data, seed_type)

        print("Starting region growing segmentation.")
        segmentation = region_growing(scan_data, seeds)

        print("Improving segmentation by morphological information.")
        segmentation = improve_by_morphological_operation(segmentation)

        os.makedirs(output_dir, exist_ok=True)
        nifti_file_name = os.path.basename(nifti_image_path).replace(
            ".nii.gz", "bronchial_seg_.nii.gz"
        )
        output_file_path = os.path.join(output_dir, nifti_file_name)

        print(f"Saving segmentation result to {output_file_path}")
        new_img = nib.Nifti1Image(segmentation.astype(np.uint8), nifti_image.affine)
        nib.save(new_img, output_file_path)
        print(f"Saved {nifti_file_name} to {output_file_path}")

        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 0
