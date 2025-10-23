import os

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset
from torchvision.datasets import MNIST, Imagenette
from torchvision import transforms

from cnn.augmentations import imagenette_base_transformer, mnist_base_transformer, rotate_transformer, \
    translate_transformer, resize_crop_transformer, colors_transformer

BATCH_SIZE = 64
IMAGENETTE_PATH = "datasets/imagenette2"


def load_model(dataset_name):
    return torch.load(f"results/model/{dataset_name}-best-model.pth")


def load_dataset(dataset_name, sample_size=None):
    os.makedirs("datasets", exist_ok=True)
    if dataset_name == "mnist-base":
        train_loader, test_loader = load_mnist(mnist_base_transformer(), sample_size)
    elif dataset_name == "imagenette-base":
        train_loader, test_loader = load_imagenette(imagenette_base_transformer(), sample_size)
    elif dataset_name == "mnist-translate":
        train_loader, test_loader = load_mnist(translate_transformer(), sample_size)
    elif dataset_name == "mnist-rotate":
        train_loader, test_loader = load_mnist(rotate_transformer(), sample_size)
    elif dataset_name == "imagenette-resize-crop":
        train_loader, test_loader = load_imagenette(resize_crop_transformer(), sample_size)
    elif dataset_name == "imagenette-colors":
        train_loader, test_loader = load_imagenette(colors_transformer(), sample_size)
    else:
        raise NameError(f"The name '{dataset_name}' does not match any built-in dataset.")
    return train_loader, test_loader


def load_mnist(transformer, sample_size=None):
    train_mnist = MNIST(root='datasets', train=True, download=True, transform=transformer)
    test_mnist = MNIST(root='datasets', train=False, download=True, transform=mnist_base_transformer())

    if sample_size is not None:
        train_mnist = get_samples(train_mnist, sample_size, list(set(train_mnist.targets.numpy())))

    train_loader = DataLoader(train_mnist, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_mnist, batch_size=BATCH_SIZE)

    return train_loader, test_loader


def load_imagenette(transformer, sample_size=None):
    shouldDownload = True if not os.path.exists(IMAGENETTE_PATH) else False
    train_imagenette = Imagenette(root='datasets', download=shouldDownload, split="train", transform=transformer)
    test_imagenette = Imagenette(root='datasets', download=shouldDownload, split="val", transform=imagenette_base_transformer())

    if sample_size is not None:
        train_imagenette = get_samples(train_imagenette, sample_size, list({label for _, label in train_imagenette.class_to_idx.items()}))

    train_loader = DataLoader(train_imagenette, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_imagenette, batch_size=BATCH_SIZE)

    return train_loader, test_loader


def get_samples(dataset, total_size, classes):
    """
    Gets equal amount of samples from a dataset for each class. Run before DataLoader
    :param (Dataset) dataset: dataset to get samples from
    :param (int) total_size: total number of samples
                            - must consider number of classes and minimal samples in classes available
    :param (list) classes: list of classes in dataset
    :return:
    """
    samples_per_class = total_size // len(classes)

    # Grupowanie indeksów po klasach
    indices_per_class = {label: [] for label in classes}
    for idx, (img, label) in enumerate(dataset):
        if len(indices_per_class[label]) < samples_per_class:
            # jeśli nie przekroczono liczby przykładów w klasie aktualnego zdjęcia, dodaj jego index do zbioru
            indices_per_class[label].append(idx)
        if all(len(v) == samples_per_class for v in indices_per_class.values()):
            # jeśli wszystkie klasy maja zebraną liczbę przykładów przerwij
            break

    # Zbieramy zdjęcia z wybranych indeksów
    selected_indices = []
    for label_indices in indices_per_class.values():
        selected_indices.extend(label_indices)

    # Tworzymy podzbiór
    return Subset(dataset, selected_indices)


def augment_all_samples(loader, samples_per_class, transformer):
    images = []
    labels = []

    for batch_imgs, batch_labels in loader:
        for img, label in zip(batch_imgs, batch_labels):
            print(img)
            pil_img = transforms.ToPILImage()(img)  # konwertuj obraz z Tensor do PIL Image żeby wykonać transformację

            # Wykonaj augmentację samples_per_class razy
            for _ in range(samples_per_class):
                aug_img = transformer(pil_img)  # zastosuj transformację
                images.append(aug_img)
                labels.append(label)

    # Utwórz nowy dataset z augmentacjami
    augmented_dataset = TensorDataset(torch.stack(images), torch.tensor(labels))
    return DataLoader(augmented_dataset, batch_size=BATCH_SIZE, shuffle=True)