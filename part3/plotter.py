import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from captum.attr import visualization as viz

matplotlib.use('TkAgg')  # Or 'Qt5Agg', 'Agg', etc.


def visualize_cnn_attribution(input_tensor: torch.Tensor, true_label, pred_label, attribution_tensor: torch.Tensor, label_dictionary, infid, sens,
                              segments=None):
    """
    Show original image and attribution side by side using Captum and Matplotlib.
    """
    # Ensure input is [H, W, C]
    input_np = input_tensor.detach().cpu().permute(1, 2, 0).numpy()
    attr_np = attribution_tensor.detach().cpu().permute(1, 2, 0).numpy()

    # Normalize input for display
    input_np = (input_np - input_np.min()) / (input_np.max() - input_np.min() + 1e-8)

    number_of_columns = 2

    if segments is not None:
        number_of_columns += 1

    fig, axs = plt.subplots(1, number_of_columns, figsize=(10, 4))
    axs_iter = iter(axs)

    if segments is not None:
        ax = next(axs_iter)
        segmented_img = image_segmentation(segments)
        ax.imshow(segmented_img)
        ax.axis("off")
        ax.set_title("SLIC Segmentation")

    ax = next(axs_iter)

    ax.imshow(input_np)
    ax.axis("off")
    ax.set_title(f"Original Image\nActual: {label_dictionary[true_label]},\nPredicted: {label_dictionary[pred_label]}", fontsize=8)

    ax = next(axs_iter)

    viz.visualize_image_attr(
        attr_np,
        input_np,
        method="heat_map",
        sign="all",
        show_colorbar=True,
        plt_fig_axis=(fig, ax),
        use_pyplot=False,
    )
    ax.set_title(f"Attribution Heatmap\nInfidelity: {infid:.4f},\nSensitivity: {sens:.4f}", fontsize=8)


def image_segmentation(segments):
    # Color each segment randomly (like your right image)
    def color_segments_randomly(segments):
        output = np.zeros((*segments.shape, 3))
        for seg_val in np.unique(segments):
            color = np.random.rand(3)  # Random RGB color
            output[segments == seg_val] = color
        return output

    colored_segments = color_segments_randomly(segments)

    return colored_segments

def visualize_multiple_example_attribution(attribution_info, true_label, label_dictionary, features, measures):
    example_labels = [f"p{i} (Pred label: {label}, Infid.: {measures[i][0]:.4f}, Sens.: {measures[i][1]:.4f})" for i, (label, _) in enumerate(attribution_info)]
    attributions = [example_attributions for _, example_attributions in attribution_info]
    feature_names = [f"{features[i] if features else i}" for i in range(len(attributions[0]))]

    # Convert to numpy array for easier computations
    attributions = np.array(attributions)
    num_examples, num_features = attributions.shape

    # Bar width and positions
    bar_width = 0.1
    indices = np.arange(num_features)

    # Compute average attribution per feature
    avg_attributions = attributions.mean(axis=0)
    # Compute group centers for placing the average line
    group_centers = indices + bar_width * (num_examples - 1) / 2

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot grouped bars
    for i in range(num_examples):
        ax.bar(indices + i * bar_width, attributions[i], width=bar_width, label=example_labels[i])

    # Overlay average line
    ax.plot(group_centers, avg_attributions, marker='o', linestyle='--', label='Average')

    # Aesthetics
    ax.set_ylabel('Attribution Value')
    ax.set_title(f'Feature Attributions (Actual label: {label_dictionary[true_label]} - {true_label})')
    ax.set_xticks(indices + bar_width * (num_examples - 1) / 2)
    ax.set_xticklabels(feature_names)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')  # <- Add this line

    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
