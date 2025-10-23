import os

import matplotlib
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
from torch.utils.data import DataLoader

from data_loader import load_dataset
from extraction.mnist_fill_dataset import MNISTFillDataset
from extraction.mnist_gradients_dataset import MNISTGradientsDataset
from extraction.mnist_loops_and_vertical_fill_dataset import MNISTLoopsAndVerticalFillDataset
from extraction.mnist_symetry_dataset import MNISTSymetryDataset
from mlp.loader import load_model
from mlp.training import find_best_model
from numpy_dataset import NumpyDataset
from plotter import plot_decision_boundary, save_plot
from separability.process import process_separability_experiment

matplotlib.use('TkAgg')

BATCH_SIZE = 64


def run_extract():
    dataset1 = MNISTLoopsAndVerticalFillDataset()
    dataset1._load_or_extract('None', True)
    dataset1._load_or_extract('None', False)

    dataset2 = MNISTGradientsDataset()
    dataset2._load_or_extract('None', True)
    dataset2._load_or_extract('None', False)

    dataset3 = MNISTSymetryDataset()
    dataset3._load_or_extract('None', True)
    dataset3._load_or_extract('None', False)

    dataset4 = MNISTFillDataset()
    dataset4._load_or_extract('None', True)
    dataset4._load_or_extract('None', False)


def run_separability(dataset_name):
    X_train, X_test, y_train, y_test = load_dataset(dataset_name)

    X = np.concatenate((X_train, X_test), axis=0)
    y_true = np.concatenate((y_train, y_test), axis=0)

    np.random.seed(42)
    indices = np.random.choice(len(X), size=1000, replace=False)
    X = X[indices]
    y_true = y_true[indices]

    label_x = None
    label_y = None

    if dataset_name == 'mnist-loops-and-vertical-fill':
        label_x = "Number of loops"
        label_y = "Vertical fill"

    if dataset_name == 'mnist-symetry':
        label_x = "Vertical symetry"
        label_y = "Horizontal symetry"

    process_separability_experiment(dataset_name, X, y_true, label_x, label_y)


def run_best_model_search(dataset_name, input_size, num_classes):
    X_train, X_test, y_train, y_test = load_dataset(dataset_name)
    train_dataset, test_dataset = NumpyDataset(X_train, y_train), NumpyDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    find_best_model(input_size, num_classes, train_loader, test_loader, dataset_name)


def run_model_classification(dataset_name):
    X_train, X_test, y_train, y_test = load_dataset(dataset_name)

    model = load_model(dataset_name)

    plot_variants(model, X_train, y_train, dataset_name, True)
    plot_variants(model, X_test, y_test, dataset_name, False)


def plot_variants(model, X, y, dataset_name, is_train_set):
    os.makedirs("results", exist_ok=True)

    if len(X[0]) == 2:
        plot_decision_boundary(X, y, model.predict)
        title = f"Decision boundary: {dataset_name}" + ("(train set)" if is_train_set else "(test set)")
        save_plot(f"results/{dataset_name}-decision-boundary-{"train" if is_train_set else "test"}.png", title=title)

    ConfusionMatrixDisplay.from_predictions(y, model.predict(X))
    title = f"Confusion matrix: {dataset_name}" + ("(train set)" if is_train_set else "(test set)")
    save_plot(f"results/{dataset_name}-confusion-matrix-{"train" if is_train_set else "test"}.png", title=title)


real_variants = [
    ("iris", 4, 3),
    ("wine", 13, 3),
    ("cancer", 30, 2),
    ("mnist-full", 784, 10)
]

mnist_variants = [
    ("mnist-loops-and-vertical-fill", 2, 10),
    ("mnist-symetry", 2, 10),
    ("mnist-gradients", 16, 10),
    ("mnist-fill", 16, 10)
]


def main():
    print("Running separability experiment...")
    for name, _, _ in mnist_variants:
        run_separability(name)
    print("Running separability experiment... Done")

    print("Running best model search...")
    for name, input_size, num_classes in real_variants + mnist_variants:
        run_best_model_search(name, input_size, num_classes)
    print("Running best model search... Done")

    print("Running model classification...")
    for name, _, _ in real_variants + mnist_variants:
        run_model_classification(name)
    print("Running model classification... Done")


if __name__ == "__main__":
    main()
    # run_extract()
    # get_examples()
