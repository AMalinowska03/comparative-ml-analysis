from collections import defaultdict
import numpy as np
from sklearn.datasets import load_wine, load_breast_cancer

from data_loader import load_dataset, load_model_by_name


def find_wrong_predictions(model_name, limit=100):
    model = load_model_by_name(model_name)
    model = model.to("cpu")
    _, test_loader = load_dataset(model_name)

    print("Wrong predictions:\n")

    wrong_predictions_counter = 0
    for batch_X, batch_y in test_loader:
        if wrong_predictions_counter > limit:
            break

        predictions = model(batch_X).argmax(dim=1)
        for not_matching in np.where(batch_y != predictions)[0]:
            wrong_predictions_counter += 1
            print(f"Label: {batch_y[not_matching]}, Index: {not_matching}")


def find_5_indices_per_class(data_loader, num_classes=None):
    class_to_indices = defaultdict(list)

    current_index = 0
    for inputs, targets in data_loader:
        for i in range(len(targets)):
            label = targets[i].item()
            if len(class_to_indices[label]) < 3:
                class_to_indices[label].append(current_index + i)

        # Stop early if all classes have 5 examples
        if num_classes and all(len(class_to_indices[c]) >= 3 for c in range(num_classes)):
            break

        current_index += len(targets)

    return sorted([(label, indices) for label, indices in class_to_indices.items()])

def get_labels():
    wine = load_wine()
    print(wine.target_names)

    cancer = load_breast_cancer()
    print(cancer.target_names)
