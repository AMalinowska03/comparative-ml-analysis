import os

import numpy as np
from plotter import plot_scores, plot_voronoi_diagram, save_plot

from .clustering.dbscan_clustering import DBSCANClustering
from .clustering.kmeans_clustering import KMeansClustering
from .scoring.adjusted_rand_scoring import AdjustedRandScoring
from .scoring.completeness_scoring import CompletenessScoring
from .scoring.homogeneity_scoring import HomogeneityScoring
from .scoring.silhouette_scoring import SilhouetteScoring

RESULTS_DIR = "separability/results"


def process_separability_experiment(dataset_name, X, y_true, label_x=None, label_y=None):
    experiments = ['1', '2']
    algorithms = {'kmeans': range(2, 17), 'dbscan': [i / 100 for i in range(500, 1000, 20)]}
    if dataset_name in ["mnist-loops-and-vertical-fill"]:
        algorithms = {'kmeans': range(2, 17), 'dbscan': [i / 1000 for i in range(800, 1200, 20)]}
    if dataset_name in ["mnist-symetry"]:
        algorithms = {'kmeans': range(2, 17), 'dbscan': [i / 1000 for i in range(50, 300, 20)]}
    if dataset_name in ["mnist-fill"]:
        algorithms = {'kmeans': range(2, 17), 'dbscan': [i / 100 for i in range(30, 80, 2)]}

    for experiment in experiments:
        for algorithm, param_range in algorithms.items():
            _process_separability_experiment(dataset_name, X, y_true, param_range, algorithm, experiment)

    if len(X[0]) == 2:
        _plot_voronoi_diagram_for_kmeans(X, y_true, len(set(y_true)), dataset_name, label_x, label_y)


def _process_separability_experiment(dataset_name, X, y_true, param_range, algorithm, experiment):
    """
    Processes a clustering experiment based on the provided dataset path, algorithm, and experiment type.

    The function loads the dataset, scales the data, performs clustering using the specified algorithm
    (KMeans or DBSCAN), calculates evaluation metrics, and generates plots of the results.
    If the data is 2D, it also generates Voronoi diagrams for the best and worst results.

    Args:
        path (str): Path to the dataset file or the name of a built-in dataset (e.g., "iris", "wine", "cancer").
        algorithm (str): Clustering algorithm to use ("kmeans" or "dbscan").
        experiment (str): Experiment type ("1" or "2"), determining the evaluation metrics to calculate.

    Returns:
        None: The function generates and saves plots in the `results` folder.
    """
    process_info = f"{dataset_name}-{algorithm}-experiment-{experiment}"
    print(f"Processing separability experiment for {process_info}...")

    if algorithm == "kmeans":
        model = KMeansClustering(param_range)
        x_axis_label = "n_clusters"
    elif algorithm == "dbscan":
        model = DBSCANClustering(param_range)
        x_axis_label = "eps"
    else:
        raise ValueError("Algorithm must be 'kmeans' or 'dbscan'")

    print(f"Calculating predictions for {process_info}...")
    predictions = model.calculate_predictions(X)
    print(f"Calculating predictions for {process_info}... Done")

    if experiment == "1":
        print(f"Calculating silhouette score for {process_info}...")
        scores = {
            "silhouette": SilhouetteScoring().score(X, predictions[:, 1]),
        }
        print(f"Calculating silhouette score for {process_info}... Done")
    elif experiment == "2":
        print(f"Calculating adjusted rand, homogeneity and completeness score for {process_info}...")
        scores = {
            "adjusted_rand_score": AdjustedRandScoring().score(y_true, predictions[:, 1]),
            "homogeneity_score": HomogeneityScoring().score(y_true, predictions[:, 1]),
            "completeness_score": CompletenessScoring().score(y_true, predictions[:, 1]),
        }
        print(f"Calculating adjusted rand, homogeneity and completeness score for {process_info}... Done")
    else:
        raise ValueError("Experiment must be '1' or '2'")

    best_score_index, worst_score_index, best_score, worst_score = get_best_and_worst_score(scores)

    if best_score_index is not None:
        scores_plot_file_name = f'{RESULTS_DIR}/{process_info}.png'
        print(f"Plotting scores for {process_info}...")
        plot_scores(predictions, scores, x_axis_label)
        title = f'Best results for {dataset_name}: {x_axis_label}={predictions[best_score_index][0]}'
        save_plot(scores_plot_file_name, title=title, legend=True)
        print(f"Plotting scores for {process_info}... Done")

    print(f"Processing separability experiment for {process_info}... Done")


def _plot_voronoi_diagram_for_kmeans(X, y_true, n_clusters, dataset_name, label_x=None, label_y=None):
    model = KMeansClustering(range(n_clusters, n_clusters + 1))
    x_axis_label = "n_clusters"

    predictions = model.calculate_predictions(X)

    title = f'Result for {dataset_name} ({x_axis_label}={n_clusters})'
    best_file_name = f'{RESULTS_DIR}/{dataset_name}-voronoi.png'
    plot_voronoi_diagram(X, y_true, predictions[:, 1][0], predictions[0][2], False, label_x, label_y)
    save_plot(best_file_name, title)
    print(f"Plotting voronoi diagram for kmeans with {n_clusters} clusters... Done")


def get_best_and_worst_score(scores):
    """
    Finds the indices and values of the best and worst average scores.

    The function calculates the average values of the provided score metrics
    and identifies the indices and values of the highest and lowest averages.

    Args:
        scores (dict): A dictionary where keys are metric names (e.g., "silhouette"),
                       and values are lists or arrays of scores for each clustering result.

    Returns:
        tuple: A tuple containing:
            - best_score_index (int): Index of the highest average score.
            - worst_score_index (int): Index of the lowest average score.
            - best_score (float): The highest average score value.
            - worst_score (float): The lowest average score value.
    """
    avg = np.mean(np.array(list(scores.values())), axis=0)  # axis=0 means for each column

    if np.all(np.isnan(avg)):
        return None, None, None, None

    best_score_index = np.nanargmax(avg)
    worst_score_index = np.nanargmin(avg)
    best_score = avg[best_score_index]
    worst_score = avg[worst_score_index]

    return best_score_index, worst_score_index, best_score, worst_score
