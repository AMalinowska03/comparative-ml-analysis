import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogLocator, LogFormatterExponent, NullLocator

DISTANCE_FROM_BORDER = 0.1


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


def plot_scores(predictions, scores, x_axis_label, vertical_lines=True):
    """
    Rysuje wykres dokładności w zależności od wartości hiperparametru.

    Args:
        predictions (np.ndarray): Tablica zawierająca wartości hiperparametru.
        scores (dict): Słownik, gdzie klucze to nazwy metryk, a wartości to listy wyników.
        x_axis_label (str): Etykieta osi X.
        vertical_lines (bool, optional): Czy rysować pionowe linie pomocnicze. Domyślnie True.

    Returns:
        None: Funkcja rysuje wykres i nie zwraca żadnej wartości.
    """
    plt.figure(figsize=(8, 6))

    classification_params = predictions[:, 0]

    width = len(scores) # changing width to see where each line goes
    for name, values in scores.items():
        plt.plot(classification_params, values, label=name, linewidth=width)
        width -= 1

    plt.ylim(-0.05, 1.05)
    plt.xlabel(x_axis_label)

    if vertical_lines:
        for x in predictions:
            plt.axvline(x=x[0], color='gray', linestyle='--', linewidth=1.5, alpha=0.5)


def apply_log_x_axis(label):
    """
    Ustawia skalę logarytmiczną dla osi X.

    Args:
        label (str): Etykieta osi X.

    Returns:
        None: Funkcja modyfikuje skalę osi X i nie zwraca żadnej wartości.
    """
    plt.xscale("log")
    plt.gca().xaxis.set_major_locator(LogLocator(base=10.0))
    plt.gca().xaxis.set_major_formatter(LogFormatterExponent(base=10))
    plt.gca().xaxis.set_minor_locator(NullLocator())
    plt.xlabel(f"log({label})")


def save_plot(file_name, title=None, legend=False):
    if title is not None:
        plt.title(title)
    if legend:
        plt.legend()
    plt.tight_layout()
    plt.savefig(file_name)
    plt.close()
