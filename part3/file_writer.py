import os
import csv

from matplotlib import pyplot as plt
from pyexpat import features

PLOT_DIR = "results/plots"
CSV_DIR = "results/csv"


def save_plot(file_name):
    plt.tight_layout()

    os.makedirs(PLOT_DIR, exist_ok=True)

    plt.savefig(f"{PLOT_DIR}/{file_name}")
    plt.close()


def save_to_csv(file_name, rows):
    os.makedirs(CSV_DIR, exist_ok=True)

    with open(f"{CSV_DIR}/{file_name}", "w", newline="") as csvfile:
        writer = csv.writer(csvfile)

        for row in rows:
            writer.writerow(row)


def prepare_mlp_attribution_info(attributions):
    flat_attr = attributions.flatten()

    features_attribution = []
    for idx, val in enumerate(flat_attr):
        scalar_val = val.item() if hasattr(val, 'item') else float(val)
        features_attribution.append(scalar_val)

    return features_attribution


def prepare_attribution_content(content, true_label, label_dictionary):
    predicted_labels = [predicted_label for predicted_label, _ in content]
    feature_attributions = [attributions for _, attributions in content]

    formatted_content = []
    header = [f"True label: {label_dictionary[true_label]}"] + [f"p{i + 1} (Pred label: {label_dictionary[label]})" for i, label in enumerate(predicted_labels)] + ["Average"]
    formatted_content.append(header)

    features_attributions = list(zip(*feature_attributions))  # Transpose to get features in rows
    for i, feature_attributions in enumerate(features_attributions):
        average = sum(feature_attributions) / len(feature_attributions)
        formatted_row = [f"Feature {i + 1}"] + [f"{attr:.5f}" for attr in feature_attributions] + [f"{average:.5f}"]
        formatted_content.append(formatted_row)

    return formatted_content
