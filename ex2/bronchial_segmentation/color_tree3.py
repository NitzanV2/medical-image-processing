"""
Center-of-mass based bronchial branch labeling across axial slices.

Builds per-component label mappings with diameter/center tracking, filters and
reorders short or artifactual labels, and applies the mapping to a segmentation.
"""

from scipy.ndimage import center_of_mass, label as nd_label
import numpy as np
import nibabel as nib
from skimage.morphology import binary_closing, binary_opening, ball, remove_small_holes

SEARCH_DEPTH = 10  # Example search depth value


def save_nifti_file(data, affine, filepath):
    """Save a volume array as a NIfTI file at ``filepath``."""
    print(f"Saving NIFTI data to {filepath}")
    nifti_img = nib.Nifti1Image(data, affine)
    nib.save(nifti_img, filepath)
    print("NIFTI data saved successfully")


def calculate_diameter(component_mask, center):
    """Estimate component diameter as twice the max distance from ``center`` to mask voxels."""
    edge_voxels = np.argwhere(component_mask)
    if len(edge_voxels) == 0:
        return 0.0
    distances = np.linalg.norm(edge_voxels - center, axis=1)
    return distances.max() * 2  # Diameter is twice the maximum distance to the center


def preprocess_segmentation(segmentation):
    """Apply binary closing then opening with ball structuring elements."""
    print("Preprocessing segmentation with binary closing and opening")
    # Define a small structuring element
    struct_element1 = ball(1)  # You can adjust the size as needed
    struct_element2 = ball(4)

    # Perform binary closing followed by binary opening
    closed_segmentation = binary_closing(segmentation, struct_element1)
    preprocessed_segmentation = binary_opening(closed_segmentation, struct_element2)
    # print("Removing small holes")
    # no_small_objects_preprocessed_segmentation = remove_small_holes(preprocessed_segmentation, 30)

    print("Preprocessing complete")
    return preprocessed_segmentation


def build_label_mapping(segmentation, threshold=SEARCH_DEPTH):
    """Walk slices top-to-bottom and map connected components to branch labels."""
    print("Building label mapping")

    # # Preprocess the segmentation
    # segmentation = preprocess_segmentation(segmentation)

    labeled_segmentation = np.zeros_like(segmentation)
    labels_mapping = {}

    def label_connected_components(segmentation_slice, current_label, z, previous_num_labels):
        non_empty_mask = segmentation_slice > 0
        if not np.any(non_empty_mask):
            return np.zeros_like(segmentation_slice), current_label, 0

        component_labels, num_labels = nd_label(non_empty_mask)

        if num_labels > previous_num_labels:
            component_centers = [(label_num, center_of_mass(segmentation_slice, component_labels, label_num)) for
                                 label_num in range(1, num_labels + 1)]
            component_centers.sort(key=lambda x: x[1][0])  # Sort by x-coordinate (left-right)

            for label_num, component_center in component_centers[:2]:  # Create 2 new labels
                component_mask = (component_labels == label_num)
                component_diameter = calculate_diameter(component_mask, component_center)
                labeled_segmentation[:, :, z][component_mask] = current_label
                labels_mapping[current_label] = {
                    'start_slice': z,
                    'end_slice': z,
                    'centers': [component_center],
                    'diameters': [component_diameter]
                }
                print(f"New label {current_label} added at slice {z}, number of components: {num_labels}")
                current_label += 1
        else:
            for label_num in range(1, num_labels + 1):
                component_mask = (component_labels == label_num)
                current_center = center_of_mass(segmentation_slice, component_labels, label_num)
                closest_label = min(labels_mapping, key=lambda k: np.linalg.norm(
                    np.array(labels_mapping[k]['centers'][-1]) - np.array(current_center)))
                labeled_segmentation[:, :, z][component_mask] = closest_label
                labels_mapping[closest_label]['end_slice'] = z
                labels_mapping[closest_label]['centers'].append(current_center)
                labels_mapping[closest_label]['diameters'].append(calculate_diameter(component_mask, current_center))
                print(f"Reusing label {closest_label} at slice {z}, number of components: {num_labels}")

        return component_labels, current_label, num_labels

    current_label = 1
    previous_num_labels = 0

    for z in range(segmentation.shape[2]-1, -1, -1):  # Start from the top and work down
        component_labels, current_label, num_labels = label_connected_components(segmentation[:, :, z], current_label,
                                                                                 z, previous_num_labels)
        previous_num_labels = num_labels

    # Compute moving averages for centers and diameters
    for label, attributes in labels_mapping.items():
        centers = np.array(attributes['centers'])
        diameters = np.array(attributes['diameters'])
        attributes['center_avg'] = centers.mean(axis=0)
        attributes['diameter_avg'] = diameters.mean()
        print(
            f"Label {label}: Slices {attributes['start_slice']} to {attributes['end_slice']},"
            f" Center Avg: {attributes['center_avg']}, Diameter Avg: {attributes['diameter_avg']}")

    print("Label mapping complete")
    return labels_mapping


def filter_and_reorder_labels(labels_mapping, min_slices, diam_min_threshold=0.05, center_threshold=10.0,
                              diameter_threshold=8.0):
    """Filter short/thin labels, merge similar neighbors, and renumber consecutively."""
    print(
        f"Filtering and reordering labels with minimum length {min_slices} slices and minimum diameter {diam_min_threshold}")

    # Filter out labels with diameters smaller than the specified minimum threshold
    initial_filtered_labels = {label: attributes for label, attributes in labels_mapping.items()
                               if attributes['diameter_avg'] >= diam_min_threshold}

    print(f"Labels remaining after initial diameter filtering: {len(initial_filtered_labels)}")

    # Combine neighboring labels with similar centers and diameters
    def should_combine(attributes1, attributes2):
        center_distance = np.linalg.norm(np.array(attributes1['center_avg']) - np.array(attributes2['center_avg']))
        diameter_difference = abs(attributes1['diameter_avg'] - attributes2['diameter_avg'])
        return center_distance < center_threshold and diameter_difference < diameter_threshold

    combined_labels = {}
    used_labels = set()
    for old_label, attributes in sorted(initial_filtered_labels.items()):
        if old_label in used_labels:
            continue
        combined_label_attributes = attributes
        for compare_label, compare_attributes in initial_filtered_labels.items():
            if compare_label != old_label and compare_label not in used_labels:
                if should_combine(combined_label_attributes, compare_attributes):
                    print(f"Combining label {old_label} with {compare_label}")
                    combined_label_attributes['end_slice'] = max(combined_label_attributes['end_slice'],
                                                                 compare_attributes['end_slice'])
                    combined_label_attributes['end_slice'] = max(combined_label_attributes['end_slice'],
                                                                 compare_attributes['end_slice'])
                    combined_label_attributes['centers'].extend(compare_attributes['centers'])
                    combined_label_attributes['diameters'].extend(compare_attributes['diameters'])
                    used_labels.add(compare_label)
        combined_labels[old_label] = combined_label_attributes
        used_labels.add(old_label)

    # Compute moving averages for centers and diameters for combined labels
    for label, attributes in combined_labels.items():
        centers = np.array(attributes['centers'])
        diameters = np.array(attributes['diameters'])
        attributes['center_avg'] = centers.mean(axis=0)
        attributes['diameter_avg'] = diameters.mean()

    print("Combining complete. Now filtering labels.")

    # Filter out labels that are shorter than the specified threshold
    filtered_labels = {label: attributes for label, attributes in combined_labels.items()
                       if (attributes['end_slice'] - attributes['start_slice'] + 1) >= min_slices}

    # Reorder the remaining labels to have no gaps
    new_labels_mapping = {}
    new_label = 1
    for old_label, attributes in sorted(filtered_labels.items()):
        new_labels_mapping[new_label] = attributes
        print(f"Reordering label {old_label} to {new_label}")
        new_label += 1

    print("Filtering, combining, and reordering complete")
    return new_labels_mapping


def label_unprocessed_segmentation(unprocessed_segmentation, labels_mapping, affine, output_filepath):
    """Assign nearest mapped branch labels to each component and save as NIfTI."""
    print("Labeling unprocessed segmentation based on mapping")
    labeled_segmentation = np.zeros_like(unprocessed_segmentation)

    def find_closest_label(component_center):
        closest_label = min(labels_mapping,
                            key=lambda k: np.linalg.norm(
                                np.array(labels_mapping[k]['center_avg']) - np.array(component_center)))
        return closest_label

    # Label each slice in the unprocessed segmentation
    for z in range(unprocessed_segmentation.shape[2]):
        segmentation_slice = unprocessed_segmentation[:, :, z]
        non_empty_mask = segmentation_slice > 0
        if np.any(non_empty_mask):
            component_labels, num_labels = nd_label(non_empty_mask)
            for label_num in range(1, num_labels + 1):
                component_mask = (component_labels == label_num)
                component_center = center_of_mass(segmentation_slice, component_labels, label_num)
                closest_label = find_closest_label(component_center)
                labeled_segmentation[:, :, z][component_mask] = closest_label
                print(f"Labeled component at slice {z} with label {closest_label}")

    # Save the labeled segmentation to a NIFTI file
    save_nifti_file(labeled_segmentation.astype(np.float32), affine, output_filepath)

    print("Labeling unprocessed segmentation complete")
    return labeled_segmentation
