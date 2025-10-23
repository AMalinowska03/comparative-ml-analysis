import os
from datetime import datetime

import numpy as np

from cnn.augmentations import get_transformer
from cnn.simple_cnn import CNN4Layer, CNN3Layer
from data_loader import load_dataset, load_model, augment_all_samples
from file_writer import save_training_results, get_mnist_transform_example, get_imagenette_transform_example
from plotter import plot_accuracy, plot_decision_boundary, plot_confusion_matrix, save_plot
from training import process_training


def plot_visualization_performance(model, model_name, train_loader, test_loader, plot_matrix=True):
    train_features_numpy, y_train_numpy = model.predict_features_numpy(train_loader)
    test_features_numpy, y_test_numpy = model.predict_features_numpy(test_loader)

    if plot_matrix:
        plot_confusion_matrix(model.predict_numpy(train_features_numpy), y_train_numpy, list(set(y_train_numpy)))
        save_plot(f'{model_name}-confusion-matrix-train', f'Confusion Matrix: {model_name} (train)')
        plot_confusion_matrix(model.predict_numpy(test_features_numpy), y_test_numpy, list(set(y_test_numpy)))
        save_plot(f'{model_name}-confusion-matrix-test', f'Confusion Matrix: {model_name} (test)')

    if len(train_features_numpy[0]) == 2:
        all_features = np.concatenate((train_features_numpy, test_features_numpy), axis=0)
        plot_decision_boundary(train_features_numpy, y_train_numpy, model.predict_numpy, all_features)
        save_plot(f'{model_name}-decision-boundary-train', f'Decision Boundary: {model_name} (train)')
        plot_decision_boundary(test_features_numpy, y_test_numpy, model.predict_numpy, all_features)
        save_plot(f'{model_name}-decision-boundary-test', f'Decision Boundary: {model_name} (test)')


def run_architecture_experiments(models, dataset_name):
    train_loader, test_loader = load_dataset(dataset_name)
    for model_name, model in models.items():
        full_model_name = f'{dataset_name}-{model_name}'
        train_accuracy, test_accuracy = process_training(model, train_loader, test_loader, full_model_name)
        plot_accuracy(train_accuracy, test_accuracy)
        save_plot(f'{full_model_name}-accuracy', f'Accuracy: {full_model_name}', legend=True)

        best_model = load_model(full_model_name)
        plot_visualization_performance(best_model, full_model_name, train_loader, test_loader)


def summarize_results(training_results):
    summary_results = {}
    for key, values in training_results.items():
        mean = np.mean(values)
        std = np.std(values)
        summary_results[key] = f"{mean} ({std})"
    return summary_results


def run_augmentation_experiments(best_models, augmentations, dataset_name):
    samples = [100, 200, 1000, None]

    for model_name, model_parts in best_models.items():
        training_results = {}
        for augmentation in augmentations:
            for sample_size in samples:
                full_model_name = f'{dataset_name}-{augmentation}-{sample_size if sample_size is not None else 'all'}-{model_name}'

                training_results[full_model_name] = []
                train_loader, test_loader = load_dataset(f"{dataset_name}-{augmentation}", sample_size)

                for training_number in range(10):
                    model = model_parts[0](*model_parts[1])
                    _, test_accuracy = process_training(model, train_loader, test_loader, full_model_name)

                    best_test_accuracy = max(test_accuracy)
                    training_results[full_model_name].append(best_test_accuracy)

        summary_results = summarize_results(training_results)
        save_training_results(summary_results, dataset_name, model_name)


def run_multiple_augmentations_on_example(best_models, augmentations, dataset_name):
    os.makedirs("results/model/additional", exist_ok=True)
    os.makedirs("results/plots/additional", exist_ok=True)
    for model_name, model_parts in best_models.items():
        for augmentation in augmentations:
            full_model_name_100 = f'additional/{dataset_name}-{augmentation}-100-samples-{model_name}'
            full_model_name_1000 = f'additional/{dataset_name}-{augmentation}-1000-samples-{model_name}'

            train_loader, test_loader = load_dataset(f"{dataset_name}-{augmentation}", 100)

            model = model_parts[0](*model_parts[1])
            _, test_accuracy = process_training(model, train_loader, test_loader, full_model_name_100)

            best_model = load_model(full_model_name_100)
            plot_visualization_performance(best_model, full_model_name_100, train_loader, test_loader)

            train_loader = augment_all_samples(train_loader, 10, get_transformer(augmentation))
            model = model_parts[0](*model_parts[1])
            _, test_accuracy = process_training(model, train_loader, test_loader, full_model_name_1000)

            best_model = load_model(full_model_name_1000)
            plot_visualization_performance(best_model, full_model_name_1000, train_loader, test_loader)


def run_display_augment_100_1000():
    models = ["mnist-base", "imagenette-base"]
    augmentations = {"mnist-base": ["translate", "rotate"], "imagenette-base": ["colors", "resize-crop"]}
    for model_name in models:
        for augmentation in augmentations[model_name]:
            train_loader, test_loader = load_dataset(f"{model_name}", 100)
            full_name = model_name+"-cnn-32-64-16-2"
            best_model = load_model(full_name)
            plot_visualization_performance(best_model, full_name+"-spl-100", train_loader, test_loader, plot_matrix=False)

            train_loader = augment_all_samples(train_loader, 10, get_transformer(augmentation))
            plot_visualization_performance(best_model, full_name+"-spl-1000", train_loader, test_loader, plot_matrix=False)


def run_mnist_architecture_experiments():
    mnist_models = {
        "cnn-16-32-2": CNN3Layer(1, 2, 10),
        "cnn-16-32-64": CNN3Layer(1, 64, 10),
        "cnn-32-64-16-2": CNN4Layer(1, 2, 10),
        "cnn-32-64-16-64": CNN4Layer(1, 64, 10)
    }

    run_architecture_experiments(mnist_models, "mnist-base")


def run_imagenette_architecture_experiments():
    imagenette_models = {
        "cnn-16-32-2": CNN3Layer(3, 2, 10),
        "cnn-16-32-64": CNN3Layer(3, 64, 10),
        "cnn-32-64-16-2": CNN4Layer(3, 2, 10),
        "cnn-32-64-16-64": CNN4Layer(3, 64, 10)
    }

    run_architecture_experiments(imagenette_models, "imagenette-base")


def run_mnist_augmentation_experiments():
    best_mnist_models = {
        "cnn-32-64-16-2": (CNN4Layer, (1, 2, 10)),
        "cnn-32-64-16-64": (CNN4Layer, (1, 64, 10))
    }
    augmentations = [
        "base",
        "translate",
        "rotate",
    ]

    run_augmentation_experiments(best_mnist_models, augmentations, "mnist")
    augmentations.remove("base")
    best_mnist_models.pop("cnn-32-64-16-64")
    run_multiple_augmentations_on_example(best_mnist_models, augmentations, "mnist")


def run_imagenette_augmentation_experiments():
    best_mnist_models = {
        "cnn-32-64-16-2": (CNN4Layer, (3, 2, 10)),
        "cnn-32-64-16-64": (CNN4Layer, (3, 64, 10))
    }
    augmentations = [
        "base",
        "resize-crop",
        "colors",
    ]

    run_augmentation_experiments(best_mnist_models, augmentations, "imagenette")
    augmentations.remove("base")
    best_mnist_models.pop("cnn-32-64-16-64")
    run_multiple_augmentations_on_example(best_mnist_models, augmentations, "imagenette")


def main():
    run_mnist_architecture_experiments()
    run_imagenette_architecture_experiments()
    run_mnist_augmentation_experiments()
    run_imagenette_augmentation_experiments()

    # alternatywne rozwiązanie dodatkowego eksperymentu
    # run_display_augment_100_1000()

    get_mnist_transform_example()
    get_imagenette_transform_example()


if __name__ == "__main__":
    main()
