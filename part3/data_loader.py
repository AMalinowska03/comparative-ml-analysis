import os

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST, Imagenette
from torchvision import transforms
from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from mlp.model import MNISTFullDataset, MNISTFillDataset, MNISTLoopsAndVerticalFillDataset, MNISTGradientsDataset

BATCH_SIZE = 3600
IMAGENETTE_PATH = "datasets/imagenette2"


def load_model(dataset_name: str):
    return torch.load(f"datasets/models/{dataset_name}-best-model.pth", map_location=torch.device('cpu'))


def load_model_by_name(recognizable_model_name):
    if recognizable_model_name == "mnist-2-feature":
        name = "mnist-loops-and-vertical-fill"
    elif recognizable_model_name == "mnist-multiple-feature-fill":
        name = "mnist-fill"
    elif recognizable_model_name == "mnist-multiple-feature-gradient":
        name = "mnist-fill"
    elif recognizable_model_name == "mnist-cnn":
        name = "mnist-base-cnn-64-128-576"
    elif recognizable_model_name == "imagenette-cnn":
        name = "imagenette-base-cnn-32-256-512-128-288"
    else:
        name = recognizable_model_name

    return load_model(name)


def load_dataset(dataset_name, normalize=True):
    os.makedirs("datasets", exist_ok=True)
    if dataset_name == "mnist-cnn" and normalize:
        train_loader, test_loader = load_mnist(mnist_base_transformer())
    elif dataset_name == "mnist-cnn" and not normalize:
        train_loader, test_loader = load_mnist(mnist_base_transformer_no_normalize())
    elif dataset_name == "imagenette-cnn" and normalize:
        train_loader, test_loader = load_imagenette(imagenette_base_transformer())
    elif dataset_name == "imagenette-cnn" and not normalize:
        train_loader, test_loader = load_imagenette(imagenette_base_transformer_no_normalize())
    elif dataset_name == "iris":
        X_train, X_test, y_train, y_test = prepare(load_iris())
        train_loader, test_loader = create_loader(X_train, y_train, X_test, y_test)
    elif dataset_name == "wine":
        X_train, X_test, y_train, y_test = prepare(load_wine())
        train_loader, test_loader = create_loader(X_train, y_train, X_test, y_test)
    elif dataset_name == "cancer":
        X_train, X_test, y_train, y_test = prepare(load_breast_cancer())
        train_loader, test_loader = create_loader(X_train, y_train, X_test, y_test)
    elif dataset_name == "mnist-full":
        dataset = MNISTFullDataset()
        X_train, y_train = dataset.get_train_set()
        X_test, y_test = dataset.get_test_set()
        train_loader, test_loader = create_loader(X_train, y_train, X_test, y_test)
    elif dataset_name == "mnist-multiple-feature-fill":
        dataset = MNISTFillDataset()
        X_train, y_train = dataset.get_train_set()
        X_test, y_test = dataset.get_test_set()
        train_loader, test_loader = create_loader(X_train, y_train, X_test, y_test)
    elif dataset_name == "mnist-multiple-feature-gradient":
        dataset = MNISTGradientsDataset()
        X_train, y_train = dataset.get_train_set()
        X_test, y_test = dataset.get_test_set()
        train_loader, test_loader = create_loader(X_train, y_train, X_test, y_test)
    elif dataset_name == "mnist-2-feature":
        dataset = MNISTLoopsAndVerticalFillDataset()
        X_train, y_train = dataset.get_train_set()
        X_test, y_test = dataset.get_test_set()
        train_loader, test_loader = create_loader(X_train, y_train, X_test, y_test)
    else:
        raise NameError(f"The name '{dataset_name}' does not match any built-in dataset.")
    return train_loader, test_loader


def create_loader(X_train, y_train, X_test, y_test):
    train_dataset, test_dataset = NumpyDataset(X_train, y_train), NumpyDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return train_loader, test_loader


def load_mnist(transformer):
    train_mnist = MNIST(root='datasets', train=True, download=True, transform=transformer)
    test_mnist = MNIST(root='datasets', train=False, download=True, transform=transformer)

    train_loader = DataLoader(train_mnist, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_mnist, batch_size=BATCH_SIZE)

    return train_loader, test_loader


def load_imagenette(transformer):
    shouldDownload = True if not os.path.exists(IMAGENETTE_PATH) else False
    train_imagenette = Imagenette(root='datasets', download=shouldDownload, split="train", transform=transformer)
    shouldDownload = True if not os.path.exists(IMAGENETTE_PATH) else False
    test_imagenette = Imagenette(root='datasets', download=shouldDownload, split="val", transform=imagenette_base_transformer())

    train_loader = DataLoader(train_imagenette, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_imagenette, batch_size=BATCH_SIZE)

    return train_loader, test_loader


def prepare(data):
    X, y = StandardScaler().fit_transform(data.data), data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test


def mnist_base_transformer():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])


def mnist_base_transformer_no_normalize():
    return transforms.Compose([
        transforms.ToTensor()
    ])


def imagenette_base_transformer():
    return transforms.Compose([
        transforms.Resize((224, 224)),  # Resize do wspólnego rozmiaru
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])


def imagenette_base_transformer_no_normalize():
    return transforms.Compose([
        transforms.Resize((224, 224)),  # Resize do wspólnego rozmiaru
        transforms.ToTensor()
    ])



class NumpyDataset(Dataset):
    def __init__(self, data: np.ndarray, targets: np.ndarray):
        self.data = torch.tensor(data, dtype=torch.float32)
        self.targets = torch.tensor(targets, dtype=torch.long)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        return self.data[idx], self.targets[idx]