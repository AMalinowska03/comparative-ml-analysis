import sys
import os

import matplotlib.pyplot as plt
import numpy as np
from sklearn.preprocessing import StandardScaler

from clustering.dbscan_clustering import DBSCANClustering
from clustering.kmeans_clustering import KMeansClustering
from data_loader import load_dataset
from sklearn.datasets import load_iris, load_wine, load_breast_cancer


from scoring.silhouette_scoring import SilhouetteScoring
from scoring.adjusted_rand_scoring import AdjustedRandScoring
from scoring.completeness_scoring import CompletenessScoring
from scoring.homogeneity_scoring import HomogeneityScoring
from plotter import save_plot, plot_voronoi_diagram


def main(path=None, algorithm=None, experiment=None):
    """
    Runs the main program for dataset with 2-dimensional vectors. For given file, algorithm and experiment scores are calculated and displayed on plot.
    Each plot is saved to file with name based on experiment number algorithm and filename.
    For each best and worst results are found and saved on voronoi diagram.

    Args:
        path (string or None): Path to dataset file. If none params are retrieved from system args
        algorithm (string or None): Name of algorithm: either 'kmeans' or 'dbscan'. If none params are retrieved from system args
        experiment (string or None): Number of experment: '1' or '2'. If none params are retrieved from system args

    Returns:
        None. Results are saved as diagram/plot files in results directory.

    """
    if path is None:
        path, algorithm, experiment = sys.argv[1], sys.argv[2], sys.argv[3]
    X, y_true = load_dataset(path)
    X_scaled = StandardScaler().fit_transform(X)

    if algorithm == "kmeans":
        model = KMeansClustering()
        x_axis_label = "n_clusters"
    elif algorithm == "dbscan":
        model = DBSCANClustering()
        x_axis_label = "eps"
    else:
        raise ValueError("Algorithm must be 'kmeans' or 'dbscan'")

    predictions = model.calculate_predictions(X_scaled)

    scores = {}
    best_score_index = None
    worst_score_index = None
    if experiment == "1":
        scores = {
            "silhouette": SilhouetteScoring().score(X_scaled, predictions[:, 1]),
        }
        # find index of max value of silhouette score and min value to extract best and worst amount of clusters
        best_score = max(scores['silhouette'])
        best_score_index = np.where(scores['silhouette'] == best_score)
        worst_score = min(scores['silhouette'])
        worst_score_index = np.where(scores['silhouette'] == worst_score)
        value_label = 'value'

    elif experiment == "2":
        scores = {
            "adjusted_rand_score": AdjustedRandScoring().score(y_true, predictions[:, 1]),
            "homogeneity_score": HomogeneityScoring().score(y_true, predictions[:, 1]),
            "completeness_score": CompletenessScoring().score(y_true, predictions[:, 1]),
        }
        best_score_index, worst_score_index, best_score, worst_score = get_best_and_worst_score_indices(scores)
        value_label = 'mean'

    # plot voronoi diagram for best and worst result based on scores
    best_name = f'results/experiment-{experiment}-{algorithm}-{path.split('/')[-1].split('.')[0]}-best'
    worst_name = f'results/experiment-{experiment}-{algorithm}-{path.split('/')[-1].split('.')[0]}-worst'
    plot_voronoi_diagram(X_scaled, y_true, predictions[:, 1][best_score_index[0][0]],
                         predictions[best_score_index[0][0]][2],
                         f'Best result ({x_axis_label}={predictions[best_score_index[0][0]][0]}, {value_label}={round(best_score, 2)})', best_name)
    plot_voronoi_diagram(X_scaled, y_true, predictions[:, 1][worst_score_index[0][0]],
                         predictions[worst_score_index[0][0]][2],
                         f'Worst result ({x_axis_label}={predictions[worst_score_index[0][0]][0]}, {value_label}={round(worst_score, 2)}))', worst_name)

    save_plot(predictions, scores, path, x_axis_label, experiment, algorithm)


def get_best_and_worst_score_indices(scores):
    """
    Computes the average score from multiple clustering metrics and returns
    the indices of the best and worst overall results.

    Args:
        scores (dict): A dictionary containing lists or arrays of scores with keys:
            - "adjusted_rand_score": list of float
            - "homogeneity_score": list of float
            - "completeness_score": list of float

    Returns:
        tuple:
            - best_score_index (int): Index of the best overall score (highest average)
            - worst_score_index (int): Index of the worst overall score (lowest average)
            - best_score (np.ndarray): Best of average scores
            - worst_score (np.ndarray): Worst of average scores
    """
    avg = []
    for i in range(scores['adjusted_rand_score'].size):
        # average score value is counted for each clustering
        avg.append((scores['adjusted_rand_score'][i] + scores['homogeneity_score'][i] + scores['completeness_score'][i]) / 3)

    # the higher average value the better result
    best_score = max(avg)
    best_score_index = np.where(avg == best_score)
    worst_score = min(avg)
    worst_score_index = np.where(avg == worst_score)
    # print(avg, best_score_index, "\n", worst_score_index)
    return best_score_index, worst_score_index, best_score, worst_score


def check_on_data():
    """
    Runs both algorithms and scorings for datasets iris, wine and breast cancer wisconsin
    """
    sets = {"iris": load_iris(), "wine": load_wine(), "cancer": load_breast_cancer()}
    ranges = {"iris": None, "wine": [i / 100 for i in range(100, 500, 20)], "cancer": [i / 100 for i in range(5, 1000, 100)]}
    for name, set in sets.items():
        X, y_true = set.data, set.target
        X_scaled = StandardScaler().fit_transform(X)
        model = KMeansClustering()
        x_axis_label = "n_clusters"
        predictions = model.calculate_predictions(X_scaled)
        lib_data_scores(predictions, X_scaled, y_true, name, x_axis_label, 'kmeans')

        model = DBSCANClustering(alternative_range=ranges[name])
        x_axis_label = "eps"
        predictions = model.calculate_predictions(X_scaled)
        lib_data_scores(predictions, X_scaled, y_true, name, x_axis_label, 'dbscan')


def lib_data_scores(predictions, X_scaled, y_true, name, x_axis_label, algorithm):
    """
    Calculates all scores and saves plots for silhouette and other
    Args:
        predictions (np.ndarray): A NumPy array with clustering results where each row
                                   contains parameters and corresponding score values.
                                   The first column represents the clustering parameters.
        X_scaled (np.ndarray): A NumPy array with scaled features
        y_true (np.ndarray): A NumPy array with true labels
        name (string): A string representing the name of the dataset.
        x_axis_label (string): A string representing the x-axis label.
        algorithm (string): A string representing the name of the algorithm.
    """
    scores = {
        "silhouette": SilhouetteScoring().score(X_scaled, predictions[:, 1]),
    }
    filtered_arr = scores['silhouette'][~np.isnan(scores['silhouette'])]
    best_score = max(filtered_arr)
    best_score_index = np.where(scores['silhouette'] == best_score)
    best_res = predictions[best_score_index[0][0]][0]
    save_plot(predictions, scores, name, x_axis_label, '1', algorithm,
              f'Best: {x_axis_label}={best_res}, value={round(best_score, 2)}')

    scores = {
        "adjusted_rand_score": AdjustedRandScoring().score(y_true, predictions[:, 1]),
        "homogeneity_score": HomogeneityScoring().score(y_true, predictions[:, 1]),
        "completeness_score": CompletenessScoring().score(y_true, predictions[:, 1]),
    }
    best_score_index, _, best_score, _ = get_best_and_worst_score_indices(scores)
    best_res = predictions[best_score_index[0][0]][0]
    save_plot(predictions, scores, name, x_axis_label, '2', algorithm, f'Best: {x_axis_label}={best_res}, mean={round(best_score,2)}')


if __name__ == "__main__":
    if not os.path.exists("results"):
        os.makedirs("results")
    if len(sys.argv) > 1:
        main()
    else:
        experiments = ['1', '2']
        algorithms = ['kmeans', 'dbscan']
        paths = ['datasets/2_1.csv', 'datasets/2_2.csv', 'datasets/2_3.csv',
                 'datasets/3_1.csv', 'datasets/3_2.csv', 'datasets/3_3.csv']
        for experiment in experiments:
            for algorithm in algorithms:
                for path in paths:
                    main(path, algorithm, experiment)
        # run check on library datasets
        check_on_data()

