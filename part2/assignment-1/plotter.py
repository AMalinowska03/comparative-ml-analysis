import os

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.spatial import Voronoi, voronoi_plot_2d
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

DISTANCE_FROM_BORDER = 0.1
CORNER_POINT_RATIO = 10

def plot_scores(predictions, scores, x_axis_label):
    """
    Plots the scores of different clustering results against the clustering parameters.

    The function takes in clustering predictions, score values for each clustering result,
    and a label for the x-axis. It plots each score metric (from the `scores` dictionary)
    against the clustering parameters, marking used number of clusters on the plot next to the vertical lines.

    Args:
        predictions (np.ndarray): A NumPy array with clustering results where each row
                                   contains parameters and corresponding score values.
                                   The first column represents the clustering parameters.
        scores (dict): A dictionary where the keys are score names (e.g., "adjusted_rand_score")
                       and the values are lists or arrays of scores corresponding to each clustering result.
        x_axis_label (str): The label for the x-axis, typically indicating the clustering parameters.

    Returns:
        None: The function generates and displays a plot showing the relationship between
              clustering parameters and various score metrics, with predictions indicated as vertical lines.
    """
    plt.figure(figsize=(8, 6))

    clustering_params = predictions[:, 0]
    min_score = -1
    max_score = 1

    width = len(scores) # changing width to see where each line goes
    for name, values in scores.items():
        plt.plot(clustering_params, values, label=name, linewidth=width)
        width -= 1

    plt.ylim(min_score - 0.05, max_score + 0.05)
    plt.xlabel(x_axis_label)
    plt.xticks(sorted(clustering_params))

    x_min, x_max = np.min(clustering_params), np.max(clustering_params)
    x_range = x_max - x_min
    padding = 0.01 * x_range
    for x in predictions:
        plt.axvline(x=x[0], color='gray', linestyle='--', linewidth=1.5, alpha=0.5)
        plt.text(x[0] + padding, min_score, f'{round(x[2])}', ha='left', va='bottom', fontsize=10)


def plot_decision_boundary(X, y_true, func):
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
    colors = list(mcolors.TABLEAU_COLORS.values())[:len(set(y_true))]
    color_map = mcolors.ListedColormap(colors)

    x_mesh_points = np.arange(start=X[:, 0].min() - 1, stop=X[:, 0].max() + 1, step=0.01)
    y_mesh_points = np.arange(start=X[:, 1].min() - 1, stop=X[:, 1].max() + 1, step=0.01)
    XX, YY = np.meshgrid(x_mesh_points, y_mesh_points)
    mesh_points = np.array([XX.ravel(), YY.ravel()]).T
    mesh_labels = func(mesh_points)
    plt.contourf(XX, YY, mesh_labels.reshape(XX.shape), alpha=0.35, cmap=color_map)
    plt.contour(XX, YY, mesh_labels.reshape(XX.shape), colors='black', linewidths=0.25)

    y_colors = [colors[y_true[i] % len(colors)] for i in range(len(X))]
    plt.scatter(X[:, 0], X[:, 1], c=y_colors)

    set_plot_limits(X)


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



def plot_voronoi_diagram(X, y_true, y_pred, n_clusters, legend=False, label_x=None, label_y=None):
    """
    Plots a Voronoi diagram for 2D data points clustered into groups.

    The function visualizes how points in X (with shape Nx2) are grouped according to
    predicted cluster labels (y_pred). Optionally, true labels (y_true) can be provided
    to compare predicted vs. actual clustering. If y_true is None, points won't be colored.


    All arrays are expected to be NumPy arrays.

    Args:
        X (np.ndarray): A NumPy array of shape (N, 2) containing the coordinates of the data points.
        y_true (np.ndarray or None): Optional true labels for the data points (array of size N), or None if unknown.
        y_pred (np.ndarray): Predicted cluster labels for each data point (array of size N, integers).
        n_clusters (int): Number of clusters used in the prediction.
        title (str): Title of the plot. Defaults to 'Voronoi diagram'.
        filename (str): Name of the file to save the plot. Defaults to 'voronoi_diagram'.

    Returns:
        None. The function displays and saves a plot to the given filename.
    """
    corner_points = calculate_corner_points(X)
    X_extended = np.vstack([X, corner_points])

    vor = Voronoi(X_extended)

    fig, ax = plt.subplots()
    voronoi_plot_2d(vor, ax=ax, show_vertices=False, show_points=False, line_alpha=0.1)

    for i, (x, y) in enumerate(X):
        colors = list(mcolors.TABLEAU_COLORS.values())[:max(n_clusters, 3)]

        point_color = 'black'
        if (y_true is not None):
            point_color = colors[y_true[i] % len(colors)]
        ax.plot(x, y, 'o', color=point_color)

        region = vor.regions[vor.point_region[i]]
        if not -1 in region and len(region) > 0:
            polygon = [vor.vertices[i] for i in region]
            region_color = colors[y_pred[i] % len(colors)]
            ax.fill(*zip(*polygon), color=region_color, alpha=0.35)

    if legend:
        unique_preds = np.unique(y_pred)
        legend_elements = [
            Patch(facecolor=colors[label % len(colors)], edgecolor='k', label=f'Cluster {label}')
            for label in unique_preds
        ]
        ax.legend(handles=legend_elements, title="Predicted Clusters")

    if label_x is not None:
        ax.set_xlabel(label_x)
    if label_y is not None:
        ax.set_ylabel(label_y)
    set_plot_limits(X)


def calculate_corner_points(X):
    """
    Calculates corner (phantom) points for a given set of 2D points.

    The function computes artificial corner points based on the real data points in X.
    These are typically used to ensure that the entire space is properly covered
    when plotting structures like a Voronoi diagram.

    Args:
        X (np.ndarray): A NumPy array of shape (N, 2) representing the original data points.

    Returns:
        np.ndarray: A NumPy array of shape (M, 2), where M is the number of generated corner points.
                    Each row represents a 2D point with float coordinates.
    """
    x_min, x_max = X[:, 0].min(), X[:, 0].max()
    y_min, y_max = X[:, 1].min(), X[:, 1].max()

    x_range = x_max - x_min
    y_range = y_max - y_min
    x_min_corner = x_min - CORNER_POINT_RATIO * x_range
    x_max_corner = x_max + CORNER_POINT_RATIO * x_range
    y_min_corner = y_min - CORNER_POINT_RATIO * y_range
    y_max_corner = y_max + CORNER_POINT_RATIO * y_range

    corner_points = np.array([
        [x_min_corner, y_min_corner],
        [x_min_corner, y_max_corner],
        [x_max_corner, y_min_corner],
        [x_max_corner, y_max_corner]
    ])
    return corner_points


def plot_confusion_matrix(y_true, y_pred, classes):
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=classes)

def save_plot(file_name, title=None, legend=False):
    if title is not None:
        plt.title(title)
    if legend:
        plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(file_name), exist_ok=True)

    plt.savefig(file_name)
    plt.close()
