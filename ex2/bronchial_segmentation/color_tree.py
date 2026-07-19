"""
Axial-slice connected-component labeling for bronchial tree segmentation.

Tracks component counts across CT slices, analyzes bifurcations via overlap,
and assigns consistent labels to produce a labeled bronchial tree NIfTI volume.
"""

import nibabel as nib
import numpy as np
from scipy.ndimage import label
from skimage.transform import resize
from scipy.ndimage import binary_closing
from scipy.ndimage import generate_binary_structure

OVERLAP_THRESHOLD = 0.7
STARTING_LABEL = 1

def load_nifti_file(filepath):
    print(f"Loading NIFTI data from {filepath}")
    nifti_img = nib.load(filepath)
    data = nifti_img.get_fdata()
    print("NIFTI data loaded successfully")
    return data, nifti_img.affine

def save_nifti_file(data, affine, filepath):
    print(f"Saving NIFTI data to {filepath}")
    nifti_img = nib.Nifti1Image(data, affine)
    nib.save(nifti_img, filepath)
    print("NIFTI data saved successfully")

def preprocess_slice(slice_data):
    """
    Pre-processes an axial slice using morphological closing.

    Parameters:
    slice_data (numpy array): The input axial slice.

    Returns:
    numpy array: The preprocessed axial slice.
    """
    # Ensure the slice data is a numpy array
    slice_data = np.array(slice_data)

    # Generate a small square structuring element
    structuring_element = generate_binary_structure(2, 1)  # 2D structuring element with connectivity 1

    # Perform morphological closing
    closed_slice = binary_closing(slice_data, structure=structuring_element)

    return closed_slice


def count_connected_components_per_slice(data):
    """
        Count the number of connected components in each axial slice of the data.

        Parameters:
        data (numpy array): The input data containing axial slices.

        Returns:
        dict: A dictionary where the keys are slice numbers and the values are the number of connected components in each slice.
        """
    # Dictionary to store slice number and number of connected components
    connected_components_count = {}

    # Iterate over the axial slices (3rd dimension)
    for i in range(data.shape[2]):
        slice_data = data[:, :, i]

        # Find connected components in the binary slice
        labeled_array, num_features = label(slice_data)

        # Store the count in the dictionary
        connected_components_count[i] = num_features

    return connected_components_count


def print_labeled_bounding_box(slice_data, target_size=(16, 16)):
    """
        Print the bounding box of labeled components in a slice, downsampled to a target size.

        Parameters:
        slice_data (numpy array): The input slice data.
        target_size (tuple): The target size for downsampling the bounding box (default is (16, 16)).

        Returns:
        None
        """
    # Ensure the slice data is a numpy array
    slice_data = np.array(slice_data)

    # Find the indices of the labeled components
    indices = np.argwhere(slice_data > 0)

    if indices.size == 0:
        print("No segmentation found in the slice.")
        return

    # Get the bounding box coordinates
    min_row, min_col = indices.min(axis=0)
    max_row, max_col = indices.max(axis=0)

    # Extract the bounding box region for the labeled components
    bbox_region = slice_data[min_row:max_row + 1, min_col:max_col + 1]

    # Downsample the bounding box region to the target size
    downsampled_bbox = resize(bbox_region, target_size, order=0, anti_aliasing=False, preserve_range=True)
    downsampled_bbox = np.round(downsampled_bbox).astype(int)

    # Print the downsampled bounding box with labeled components
    for row in downsampled_bbox:
        print(' '.join(map(str, row)))


def compute_bronchial_skeleton_tree(nifti_file, output_path):
    """
        Compute the bronchial skeleton tree from a NIFTI file and save the labeled segmentation.

        Parameters:
        nifti_file (str): The path to the NIFTI file.
        output_path (str): The path to save the labeled segmentation.

        Returns:
        numpy array: The final labeled segmentation.
        """
    # Load the NIfTI file
    data, affine = load_nifti_file(nifti_file)

    # Get the connected components count for each slice
    connected_components_count = count_connected_components_per_slice(data)

    # Initialize the mapping of analyzed components per slice with initial counts
    analyzed_components_per_slice = \
        {slice_num: num_components for slice_num, num_components in connected_components_count.items()}

    previous_num_components = None
    overlap_matrices = {}  # Initialize the dictionary to store overlap matrice

    for slice_num in sorted(connected_components_count.keys(), reverse=True):
        num_components = connected_components_count[slice_num]
        if previous_num_components is not None and num_components != previous_num_components:
            analysis_results = analyze_slice_similarity(data[:, :, slice_num + 1], data[:, :, slice_num])

            # Update the mapping with the analyzed results
            analyzed_components_per_slice[slice_num + 1] = analysis_results["final_num_components1"]
            analyzed_components_per_slice[slice_num] = analysis_results["final_num_components2"]
            overlap_matrices[slice_num] = analysis_results["overlap_matrix"]

        previous_num_components = num_components

    for slice_num, num_components in sorted(analyzed_components_per_slice.items(), reverse=True):
        if num_components == 0:
            continue

    #function to create final labeled segmentation based on the mapping
    final_labeled_segmentation = create_final_labeled_segmentation(analyzed_components_per_slice,
                                                                   data, STARTING_LABEL)

    #Save Labeled Segmentation
    save_nifti_file(final_labeled_segmentation.astype(np.float32), affine, output_path)

    return final_labeled_segmentation


def analyze_slice_similarity(slice1, slice2):
    """
    Analyzes the similarity between two axial slices and labels the segmentation based on bifurcations.

    Parameters:
    slice1 (numpy array): The previous axial slice.
    slice2 (numpy array): The current axial slice.

    Returns:
    dict: A dictionary with analysis results and labels for the components.
    """

    pre_labeled_slice1, initial_num_components1 = label(slice1)
    pre_labeled_slice2, initial_num_components2 = label(slice2)

    # Step 1: Pre-process slices using morphological closing to fix noise
    processed_slice1 = preprocess_slice(slice1)
    processed_slice2 = preprocess_slice(slice2)

    # Step 2: Label the slices and return the number of components
    labeled_slice1, num_components1 = label(processed_slice1)
    labeled_slice2, num_components2 = label(processed_slice2)

    # Step 3: Check if the number of components is different
    if num_components1 != num_components2:
        percentage_processed_label1, _ = process_slice_by_component_percentage(labeled_slice1)
        percentage_processed_label2, _ = process_slice_by_component_percentage(labeled_slice2)

        _, num_components1 = label(percentage_processed_label1)
        _, num_components2 = label(percentage_processed_label2)

        binary_processed_slice1 = np.array(percentage_processed_label1 > 0).astype(int)
        binary_processed_slice2 = np.array(percentage_processed_label2 > 0).astype(int)
    else:

        binary_processed_slice1 = np.array(labeled_slice1 > 0).astype(int)
        binary_processed_slice2 = np.array(labeled_slice2 > 0).astype(int)

    if num_components1 != num_components2:
        component_analysis = f"Slice 1 components: {num_components1}, Slice 2 components: {num_components2}"
        overlap_matrix = compare_overlap_percentage(binary_processed_slice1, binary_processed_slice2)
    else:
        component_analysis = "Equal"
        overlap_matrix = {}

    # Compile the analysis results
    analysis_results = {
        "initial_components1": initial_num_components1,
        "initial_components2": initial_num_components2,
        "final_num_components1": num_components1,
        "final_num_components2": num_components2,
        "component_analysis": component_analysis,
        "overlap_matrix": overlap_matrix,
        "processed_slice1": binary_processed_slice1,
        "processed_slice2": binary_processed_slice2
    }

    return analysis_results

def create_final_labeled_segmentation(analyzed_components_per_slice, data, current_label=1):
    """
    Labels connected components in the data based on the analyzed components per slice mapping.

    Parameters:
    analyzed_components_per_slice (dict): The mapping of slice numbers to the number of components in each slice.
    data (numpy array): The original data containing the slices.
    current_label (int): The current label to be assigned if components are the same.

    Returns:
    numpy array: The final labeled segmentation.
    """
    final_labeled_segmentation = np.zeros(data.shape, dtype=int)
    component_map = {}
    previous_num_components = None
    previous_labels = set()

    for slice_num in sorted(analyzed_components_per_slice.keys(), reverse=True):
        num_components = analyzed_components_per_slice[slice_num]
        slice_data = data[:, :, slice_num]
        labeled_slice, _ = label(slice_data)


        if previous_num_components is not None:
            assign_labels_to_components(labeled_slice, slice_num, component_map,
                                        final_labeled_segmentation, current_label,
                                        previous_num_components, num_components,
                                        previous_labels)
        else:
            if num_components == 1:
                component_mask = (labeled_slice == 1)
                final_labeled_segmentation[:, :, slice_num][component_mask] = current_label
                component_map[current_label] = np.mean(np.column_stack(np.where(component_mask)), axis=0)
                previous_labels.add(current_label)
            else:
                for component in range(1, num_components + 1):
                    component_mask = (labeled_slice == component)
                    final_labeled_segmentation[:, :, slice_num][component_mask] = current_label
                    component_map[current_label] = np.mean(np.column_stack(np.where(component_mask)), axis=0)
                    previous_labels.add(current_label)
                    current_label += 1

        previous_num_components = num_components

    return final_labeled_segmentation



def assign_labels_to_components(labeled_slice, slice_num, component_map, final_labeled_segmentation, current_label, previous_num_components, num_components, previous_labels):
    """
    Assigns labels to components based on the nearest previous component or assigns new labels.

    Parameters:
    labeled_slice (numpy array): The labeled slice data.
    slice_num (int): The current slice number.
    component_map (dict): The mapping of component numbers to centers.
    final_labeled_segmentation (numpy array): The final labeled segmentation array.
    current_label (int): The current label to be assigned.
    previous_num_components (int): The number of components in the previous slice.
    num_components (int): The number of components in the current slice.
    previous_labels (set): The set of labels used in the previous slice.
    """
    unique_components = np.unique(labeled_slice)
    unique_components = unique_components[unique_components != 0]  # Exclude background

    if num_components <= previous_num_components:
        used_previous_labels = set()
        for component in unique_components:
            component_mask = (labeled_slice == component)
            component_center = np.mean(np.column_stack(np.where(component_mask)), axis=0)
            nearest_previous_label = find_nearest_previous_label(component_center, component_map, used_previous_labels, previous_labels)
            if nearest_previous_label is not None:
                final_labeled_segmentation[:, :, slice_num][component_mask] = nearest_previous_label
                used_previous_labels.add(nearest_previous_label)
            else:
                final_labeled_segmentation[:, :, slice_num][component_mask] = current_label
                component_map[current_label] = component_center
                previous_labels.add(current_label)
                current_label += 1
    else:
        for component in unique_components:
            current_label += 1
            component_mask = (labeled_slice == component)
            component_center = np.mean(np.column_stack(np.where(component_mask)), axis=0)
            final_labeled_segmentation[:, :, slice_num][component_mask] = current_label
            component_map[current_label] = component_center
            previous_labels.add(current_label)



### Helper Functions
def find_nearest_previous_label(component_center, component_map, used_previous_labels, previous_labels):
    """
    Finds the nearest previous label for a given component center.

    Parameters:
    component_center (numpy array): The center of the current component.
    component_map (dict): The mapping of component numbers to centers.
    used_previous_labels (set): The set of used previous labels.
    previous_labels (set): The set of labels used in the previous slice.

    Returns:
    int: The nearest previous label or None if not found.
    """
    min_distance = float('inf')
    nearest_label = None
    for label in previous_labels:
        if label in used_previous_labels:
            continue
        center = component_map[label]
        distance = np.linalg.norm(component_center - center)
        if distance < min_distance:
            min_distance = distance
            nearest_label = label
    return nearest_label


def find_nearest_component(previous_center, labeled_slice, used_current_labels):
    """
    Finds the nearest component for a given previous center.

    Parameters:
    previous_center (numpy array): The center of the previous component.
    labeled_slice (numpy array): The labeled slice data.
    used_current_labels (set): The set of used current labels.

    Returns:
    int: The nearest component or None if not found.
    """
    unique_components = np.unique(labeled_slice)
    unique_components = unique_components[unique_components != 0]  # Exclude background

    min_distance = float('inf')
    nearest_component = None
    for component in unique_components:
        if component in used_current_labels:
            continue
        component_mask = (labeled_slice == component)
        if component_mask.any():
            component_center = np.mean(np.column_stack(np.where(component_mask)), axis=0)
            distance = np.linalg.norm(previous_center - component_center)
            if distance < min_distance:
                min_distance = distance
                nearest_component = component
    return nearest_component



def analyze_component_differences(labeled_slice1, labeled_slice2):
    """
    Analyzes the differences in components between two labeled slices.

    Parameters:
    labeled_slice1 (numpy array): The labeled previous axial slice.
    labeled_slice2 (numpy array): The labeled current axial slice.

    Returns:
    dict: A dictionary with analysis results of component differences.
    """

    # Placeholder for logic to analyze component differences
    component_differences = {}  # Replace with actual analysis results

    return component_differences

def process_slice_by_component_percentage(labeled_slice, minimum_percentage=15, minimum_voxels=0):
    """
    Calculates the voxel percentage of each component in a labeled slice and removes components
    with less than the specified minimum percentage or less than the minimum number of voxels.

    Parameters:
    labeled_slice (numpy array): The labeled slice.
    minimum_percentage (float): The minimum percentage to retain a component. Default is 15.
    minimum_voxels (int): The minimum number of voxels to retain a component. Default is 10.

    Returns:
    tuple: A tuple containing the processed labeled slice and a dictionary of voxel percentages.
    """
    # Ensure the labeled slice data is a numpy array
    labeled_slice = np.array(labeled_slice)

    # Get the total number of labeled voxels (voxels larger than 0) in the slice
    total_labeled_voxels = np.sum(labeled_slice > 0)

    if total_labeled_voxels == 0:
        return labeled_slice, {}

    # Get the unique components and their voxel counts
    unique_labels, voxel_counts = np.unique(labeled_slice, return_counts=True)

    # Calculate the voxel percentages for each component
    voxel_percentages = {label_num: (count / total_labeled_voxels) * 100 for label_num,
    count in zip(unique_labels, voxel_counts)}

    # Post-process: Remove components with less than the minimum percentage or minimum number of voxels
    processed_slice = np.copy(labeled_slice)
    for label_num, count in zip(unique_labels, voxel_counts):
        if label_num == 0:
            continue
        percentage = voxel_percentages[label_num]
        if percentage < minimum_percentage or count < minimum_voxels:
            processed_slice[labeled_slice == label_num] = 0

    return processed_slice, voxel_percentages

def custom_analysis_logic(labeled_slice, component_mask, component_map):
    """
    Custom analysis logic to decide whether to reuse or create new labels.

    Parameters:
    labeled_slice (numpy array): The labeled slice data.
    component_mask (numpy array): The mask of the current component.
    component_map (dict): The mapping of component numbers to centers.

    Returns:
    int: The label to reuse, or None to create new label.
    """
    # Placeholder for your custom analysis logic
    # Implement your logic here to decide whether to reuse an existing label or create new labels
    return None

def compare_overlap_percentage(slice1, slice2):
    """
    Compares the overlap percentage between every component in slice2 and every component in slice1.

    Parameters:
    slice1 (numpy array): The first slice.
    slice2 (numpy array): The second slice.

    Returns:
    numpy array: The overlap matrix summarizing the overlap percentages.
    """
    # Label the components in each slice
    labeled_slice1, num_components1 = label(slice1)
    labeled_slice2, num_components2 = label(slice2)

    # Initialize the overlap matrix
    overlap_matrix = np.zeros((num_components1, num_components2))

    # Calculate the overlap percentage for each pair of components
    for comp1 in range(1, num_components1 + 1):
        mask1 = (labeled_slice1 == comp1)
        for comp2 in range(1, num_components2 + 1):
            mask2 = (labeled_slice2 == comp2)
            overlap = np.logical_and(mask1, mask2)
            overlap_percentage = np.sum(overlap) / np.sum(mask2) if np.sum(mask2) > 0 else 0
            overlap_matrix[comp1 - 1, comp2 - 1] = overlap_percentage

    return overlap_matrix

def print_overlap_correlations(overlap_matrix):
    """
    Prints the overlap correlations of every pair of components between the slices.

    Parameters:
    overlap_matrix (numpy array): The overlap matrix summarizing the overlap percentages.
    """
    num_components1, num_components2 = overlap_matrix.shape
    print(f"Overlap correlations between components of slice1 and slice2:")
    for comp1 in range(num_components1):
        for comp2 in range(num_components2):
            overlap_percentage = overlap_matrix[comp1, comp2] * 100  # Convert to percentage
            print(f"Component {comp1 + 1} in slice1 and Component {comp2 + 1}"
                  f" in slice2: {overlap_percentage:.2f}% overlap")
