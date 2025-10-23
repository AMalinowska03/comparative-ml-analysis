import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

DISTANCE_FROM_BORDER = 0.5
PLOT_DIR = "results/plots"


def plot_decision_boundary(X, y_true, func, X_limits=None):
    """
    Funkcja rysująca granicę decyzyjną wyznaczaną przez funkcję klasyfikując func. Funkcja ta
    przyjmuje tablicę obiektów X o rozmiarze Nx2 (N to liczba obiektów) i zwraca tablicę liczb
    całkowitych o rozmiarze N zawierającą etykiety tych obiektów. W tym wypadku N może być
    dowolne. Argumenty X i y_true to tablice zawierające dane związane z tym samym problemem
    klasyfikacji (na przykład treningowe czy testowe). Pierwsza z nich ma rozmiar Nx2 i zawiera
    cechy N obiektów, druga zawiera N liczb całkowitych oznaczających prawdziwe etykiety tych
    obiektów. Rysując diagram należy zadbać, aby wszystkie obiekty były widoczne. Wszystkie
    rozważane tablice są tablicami NumPy.
    """
    if X_limits is None:
        X_limits = X

    colors = list(mcolors.TABLEAU_COLORS.values())[:len(set(y_true))]
    color_map = mcolors.ListedColormap(colors)

    x_mesh_points = np.arange(start=X_limits[:, 0].min() - 1, stop=X_limits[:, 0].max() + 1, step=0.01)
    y_mesh_points = np.arange(start=X_limits[:, 1].min() - 1, stop=X_limits[:, 1].max() + 1, step=0.01)
    XX, YY = np.meshgrid(x_mesh_points, y_mesh_points)
    mesh_points = np.array([XX.ravel(), YY.ravel()]).T
    mesh_labels = func(mesh_points)
    plt.contourf(XX, YY, mesh_labels.reshape(XX.shape), alpha=0.35, cmap=color_map)
    plt.contour(XX, YY, mesh_labels.reshape(XX.shape), colors='black', linewidths=0.75)

    y_colors = [colors[y_true[i] % len(colors)] for i in range(len(X))]
    plt.scatter(X[:, 0], X[:, 1], c=y_colors, s=5)

    set_plot_limits(X_limits)


def set_plot_limits(X):
    """
    Sets the plot axis limits based on the given data points.

    The function adjusts the x and y axis limits of the plot according to the minimum
    and maximum values of the input data points in X. This ensures that all points
    in the dataset are visible within the plot's bounds.

    Args:
        X (np.ndarray): A NumPy array of shape (N, 2) representing the original data points.

    Returns:
        None: The function directly modifies the plot's axis limits and does not return any value.
    """
    x_min, x_max = X[:, 0].min(), X[:, 0].max()
    y_min, y_max = X[:, 1].min(), X[:, 1].max()

    plt.xlim([x_min - DISTANCE_FROM_BORDER, x_max + DISTANCE_FROM_BORDER])
    plt.ylim([y_min - DISTANCE_FROM_BORDER, y_max + DISTANCE_FROM_BORDER])


def plot_accuracy(train_acc, test_acc):
    """
    Plots the accuracy of the model on the given training and testing data through epochs.
    :param (ndarray) train_acc: list of training accuracy values
    :param (ndarray) test_acc: list of test accuracy values
    :param (str) name: name of set-cnn
    :return: None: saves plot
    """
    epochs = range(1, len(train_acc) + 1)
    plt.plot(epochs, train_acc, label='Train Accuracy')
    plt.plot(epochs, test_acc, label='Test Accuracy')

    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')

    plt.xticks(epochs)

    plt.ylim([-0.05, 1.05])


def plot_confusion_matrix(y_true, y_pred, classes):
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=classes)


def save_plot(file_name, title=None, legend=False):
    if title is not None:
        plt.title(title)
    if legend:
        plt.legend()
    plt.tight_layout()

    os.makedirs(PLOT_DIR, exist_ok=True)

    plt.savefig(f"{PLOT_DIR}/{file_name}")
    plt.close()
