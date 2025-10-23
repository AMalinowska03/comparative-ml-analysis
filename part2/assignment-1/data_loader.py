from sklearn.datasets import load_iris, load_wine, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from extraction.mnist_fill_dataset import MNISTFillDataset
from extraction.mnist_full_dataset import MNISTFullDataset
from extraction.mnist_gradients_dataset import MNISTGradientsDataset
from extraction.mnist_intensity_dataset import MNISTIntensityDataset
from extraction.mnist_loops_and_vertical_fill_dataset import MNISTLoopsAndVerticalFillDataset
from extraction.mnist_symetry_dataset import MNISTSymetryDataset


def load_dataset(dataset_name):
    if dataset_name == "iris":
        X_train, X_test, y_train, y_test = prepare(load_iris())
    elif dataset_name == "wine":
        X_train, X_test, y_train, y_test = prepare(load_wine())
    elif dataset_name == "cancer":
        X_train, X_test, y_train, y_test = prepare(load_breast_cancer())
    elif dataset_name == "mnist-full":
        dataset = MNISTFullDataset()
        X_train, y_train = dataset.get_train_set()
        X_test, y_test = dataset.get_test_set()
    elif dataset_name == "mnist-fill":
        dataset = MNISTFillDataset()
        X_train, y_train = dataset.get_train_set()
        X_test, y_test = dataset.get_test_set()
    elif dataset_name == "mnist-gradients":
        dataset = MNISTGradientsDataset()
        X_train, y_train = dataset.get_train_set()
        X_test, y_test = dataset.get_test_set()
    elif dataset_name == "mnist-intensity":
        dataset = MNISTIntensityDataset()
        X_train, y_train = dataset.get_train_set()
        X_test, y_test = dataset.get_test_set()
    elif dataset_name == "mnist-loops-and-vertical-fill":
        dataset = MNISTLoopsAndVerticalFillDataset()
        X_train, y_train = dataset.get_train_set()
        X_test, y_test = dataset.get_test_set()
    elif dataset_name == "mnist-symetry":
        dataset = MNISTSymetryDataset()
        X_train, y_train = dataset.get_train_set()
        X_test, y_test = dataset.get_test_set()
    else:
        raise NameError(f"The name '{dataset_name}' does not match any built-in dataset.")
    return X_train, X_test, y_train, y_test


def prepare(data):
    X, y = StandardScaler().fit_transform(data.data), data.target
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_test, y_train, y_test
