import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from classification.knn_classification import KNNClassification
from classification.mlp_classification import MLPClassification
from classification.svm_classification import SVMClassification
from data_loader import load_dataset
from plotter import plot_decision_boundary, plot_scores, save_plot, apply_log_x_axis
from csv_writer import prepare_csv_file_writer, write_score_info, prepare_csv_file_writer_for_check, write_check_scores_info


def prepare_dataset(path, train_size=None, test_size=None):
    if train_size is None:
        train_size = 0.8
    if test_size is None:
        test_size = 0.2

    X, y_true = load_dataset(path)
    X_scaled = StandardScaler().fit_transform(X)
    return train_test_split(X_scaled, y_true, train_size=train_size, test_size=test_size, random_state=42)


def select_model_and_label(classification, classification_property=None):
    if classification == "knn":
        return KNNClassification(), "n_neighbors"
    elif classification == "svm":
        return SVMClassification(property=classification_property), "C"
    elif classification == "mlp":
        return MLPClassification(property=classification_property), "hls"
    raise ValueError("Unsupported classification type")


def plot_variants(X, y, predictions, best_score_idx, value_label, file_prefix, set_type, experiment_details,
                  decision_boundary=True, confusion_matrix=True):
    """
    Plot the variants of the model based on the predictions. Plots the decision boundary and confusion matrix.
    Plots set with the best, smallest and greatest model results.
    """
    tags = {"smallest": 0, "best": best_score_idx, "greatest": -1}

    for tag, idx in tags.items():
        model = predictions[idx][2]

        if decision_boundary:
            plot_decision_boundary(X, y, model.predict)
            title = f"Decision boundary: {experiment_details}-{set_type} ({value_label}={round(predictions[idx][0], 2)} - {tag})"
            save_plot(f"{file_prefix}-{set_type}-{tag}.png", title=title)

        if confusion_matrix:
            ConfusionMatrixDisplay.from_predictions(y, predictions[idx][1])
            title = f"Confusion matrix: {experiment_details}-{set_type} ({value_label}={round(predictions[idx][0], 2)} - {tag})"
            save_plot(f"{file_prefix}-{set_type}-{tag}-matrix.png", title=title)


def process_experiment(experiment_id, path, classification, classification_property=None, train_size=None, hls=None):
    """
    Przeprowadza eksperyment klasyfikacyjny na podstawie podanych parametrów.

    Funkcja przygotowuje dane, wybiera model klasyfikacyjny, oblicza predykcje i wyniki,
    a następnie generuje wykresy i zapisuje wyniki eksperymentu.

    Args:
        experiment_id (int): Identyfikator eksperymentu (np. 1, 2, 3, 4).
        path (str): Ścieżka do pliku z danymi lub nazwa wbudowanego zbioru danych (np. "iris", "wine").
        classification (str): Typ klasyfikatora (np. "knn", "svm", "mlp").
        classification_property (str, optional): Właściwość klasyfikatora (np. "C" dla SVM, "hls" dla MLP). Domyślnie None.
        train_size (float, optional): Proporcja danych przeznaczona na zbiór treningowy. Domyślnie None.
        hls (int, optional): Liczba neuronów w ukrytej warstwie dla MLP. Domyślnie None.

    Returns:
        None: Funkcja generuje wykresy i zapisuje wyniki w folderze `results`.
    """
    print(f"Processing experiment {experiment_id}...")
    # Experiment details
    property_suffix = f"-{classification_property}" if classification_property else ""
    file_name = path.split('/')[-1].split('.')[0]
    train_size_info = f"-tr-size-{train_size}" if train_size else ""
    experiment_details = f"{classification}{property_suffix}-{file_name}{train_size_info}"

    # Dataset
    X_train, X_test, y_train, y_test = prepare_dataset(path, train_size=train_size)

    # Model, predictions & scores
    print(f"Calculating predictions & scores for {experiment_details}...")
    if experiment_id == 4:
        model, value_label = MLPClassification(property=classification_property, range=range(1, 100000)), "epoch"
        train_predictions, test_predictions, train_scores, test_scores = model.calculate_predictions_with_scores(
            X_train, y_train, X_test, y_test, epoch_mode=True, hls=hls)
    else:
        model, value_label = select_model_and_label(classification, classification_property)
        train_predictions, test_predictions, train_scores, test_scores = model.calculate_predictions_with_scores(
            X_train, y_train, X_test, y_test)
    print(f"Calculating predictions & scores for {experiment_details}... Done")

    print(f"Calculating best score for {experiment_details}...")
    best_score_idx, best_score = get_best_score(train_scores if experiment_id == 1 else test_scores)
    print(f"Calculating best score for {experiment_details}... Done")

    file_name_prefix = f"results/experiment-{experiment_id}/experiment-{experiment_id}-{experiment_details}"
    best_title = (f"{experiment_details} | Best result for {'train' if experiment_id == 1 else 'test'} set: "
                  f"{value_label}={round(train_predictions[best_score_idx][0], 2)}, accuracy={round(best_score, 2)}")

    # Only for experiment 1: plotting only decision boundaries for best model
    if experiment_id == 1:
        best_model = train_predictions[best_score_idx][2]
        plot_decision_boundary(X_train, y_train, best_model.predict)
        save_plot(file_name_prefix + "-train.png", title=best_title)

        plot_decision_boundary(X_test, y_test, best_model.predict)
        save_plot(file_name_prefix + "-test.png", title=best_title)
    else: # for experiments 2, 3, and 4: plotting accuracy scores for train and test sets, decision boundaries and confusion matrices
        print(f"Plotting scores for {experiment_details}...")
        plot_scores(test_predictions, {"train accuracy": train_scores, "test accuracy": test_scores}, value_label,
                    vertical_lines=False if experiment_id == 4 else True)
        if classification == "svm":
            apply_log_x_axis(value_label)
        save_plot(file_name_prefix + ".png", title=best_title, legend=True)
        print(f"Plotting scores for {experiment_details}... Done")

        print(f"Plotting variants for {experiment_details}...")
        plot_variants(X_train, y_train, train_predictions, best_score_idx, value_label, file_name_prefix, "train",
                      experiment_details, confusion_matrix=False if experiment_id == 4 else True)
        plot_variants(X_test, y_test, test_predictions, best_score_idx, value_label, file_name_prefix, "test",
                      experiment_details, confusion_matrix=False if experiment_id == 4 else True)
        print(f"Plotting variants for {experiment_details}... Done")

    # Additional processing for experiment 4: Running same model 10 times with different random initial weights
    # First run is already done above
    if experiment_id == 4:
        with open(f"results/experiment-4/run-info-{experiment_details}.csv", 'w', newline='') as file:
            print(f"Writing run info for {experiment_details} run 1...")

            writer = prepare_csv_file_writer(file)
            write_score_info(writer, 1, train_scores, test_scores, best_score_idx)
            for i in range(2, 11):
                train_predictions, test_predictions, train_scores, test_scores = model.calculate_predictions_with_scores(
                    X_train, y_train, X_test, y_test, epoch_mode=True, hls=hls)
                best_score_idx, best_score = get_best_score(test_scores)
                print(f"Writing run info for {experiment_details} run {i}...")
                write_score_info(writer, i, train_scores, test_scores, best_score_idx)

            print(f"Writing run info for {experiment_details}... Done")

    print(f"Processing experiment {experiment_id}... Done")

def prosess_check(path):
    """
    Runs chosen classification models for given path and returns
        list of accuracy results train and test set for each model
    """
    results = []
    # KNN n_neighbours=5 train_size=0.2
    model = KNNClassification()
    X_train, X_test, y_train, y_test = prepare_dataset(path, 0.2)
    train_score, test_score = model.calculate_single_prediction_with_score(X_train, y_train, X_test, y_test, 5)
    results.append(train_score)
    results.append(test_score)

    # KNN n_neighbours=5 train_size=0.8
    model = KNNClassification()
    X_train, X_test, y_train, y_test = prepare_dataset(path, 0.8)
    train_score, test_score = model.calculate_single_prediction_with_score(X_train, y_train, X_test, y_test, 5)
    results.append(train_score)
    results.append(test_score)

    # SVM C=100 000
    model = SVMClassification(property="rbf")
    X_train, X_test, y_train, y_test = prepare_dataset(path)
    train_score, test_score = model.calculate_single_prediction_with_score(X_train, y_train, X_test, y_test, 100000)
    results.append(train_score)
    results.append(test_score)

    # SVM C=0.2
    model = SVMClassification(property="rbf")
    X_train, X_test, y_train, y_test = prepare_dataset(path)
    train_score, test_score = model.calculate_single_prediction_with_score(X_train, y_train, X_test, y_test, 0.2)
    results.append(train_score)
    results.append(test_score)

    # MLP hls=10
    model = MLPClassification(property="relu")
    X_train, X_test, y_train, y_test = prepare_dataset(path)
    train_score, test_score = model.calculate_single_prediction_with_score(X_train, y_train, X_test, y_test, 10)
    results.append(train_score)
    results.append(test_score)

    # MLP hls=50
    model = MLPClassification(property="relu")
    X_train, X_test, y_train, y_test = prepare_dataset(path)
    train_score, test_score = model.calculate_single_prediction_with_score(X_train, y_train, X_test, y_test, 50)
    results.append(train_score)
    results.append(test_score)

    print(f"set: {path}", results)
    return results


def get_best_score(scores):
    """
    Oblicza najlepszy wynik i jego indeks na podstawie podanych wyników.

    Args:
        scores (np.ndarray): Tablica wyników (np. dokładności) dla różnych wartości hiperparametru.

    Returns:
        tuple: Zawiera:
            - int: Indeks najlepszego wyniku w tablicy.
            - float: Najlepszy wynik (np. najwyższa dokładność).
    """
    avg = np.mean([scores], axis=0) # axis=0 means that mean is calculated for each column
    best_score_index = np.nanargmax(avg)
    return best_score_index, avg[best_score_index]


if __name__ == "__main__":
    # Run for experiment 1
    paths = ["datasets/2_1.csv", "datasets/2_2.csv", "datasets/2_3.csv"]
    classifications = {"svm": ["linear", "rbf"], "mlp": ["relu", "identity"]}

    for path in paths:
        for classification, properties in classifications.items():
            for property in properties:
                process_experiment(1, path, classification, property)

    # Run for experiment 2
    paths = ["datasets/2_2.csv", "datasets/2_3.csv"]
    classifications = {"knn": [None], "svm": ["rbf"], "mlp": ["relu"]}
    for path in paths:
        for classification, properties in classifications.items():
            for property in properties:
                process_experiment(2, path, classification, property)

    # Run for experiment 3
    paths = ["datasets/2_2.csv", "datasets/2_3.csv"]
    classifications = {"knn": [None], "svm": ["rbf"], "mlp": ["relu"]}

    for path in paths:
        for classification, properties in classifications.items():
            for property in properties:
                process_experiment(3, path, classification, property, train_size=0.2)

    # Run for experiment 4
    paths = ["datasets/2_3.csv"]
    classifications = {"mlp": ["relu"]}

    for path in paths:
        for classification, properties in classifications.items():
            for property in properties:
                process_experiment(4, path, classification, property, train_size=0.8, hls=14) # Example with hls=14 - chosen from experiment 2
                process_experiment(4, path, classification, property, train_size=0.2, hls=26) # Example with hls=26 - chosen from experiment 3

    paths = ["iris", "wine", "cancer"]
    classifications = {"knn": [None], "svm": ["rbf"], "mlp": ["relu"]}
    results = {}
    for path in paths:
        results.update({f"{path}": prosess_check(path)})

    with open(f"results/check-scores-info.csv", 'w', newline='') as file:
        print(f"Writing scores info for {path}...")

        writer = prepare_csv_file_writer_for_check(file)
        write_check_scores_info(writer, "knn-5-0.2-train", 0.2,  results['iris'][0], results['wine'][0], results['cancer'][0])
        write_check_scores_info(writer, "knn-5-0.2-test", 0.2, results['iris'][1], results['wine'][1], results['cancer'][1])
        write_check_scores_info(writer, "knn-5-0.8-train", 0.8, results['iris'][2], results['wine'][2], results['cancer'][2])
        write_check_scores_info(writer, "knn-5-0.8-test", 0.2, results['iris'][3], results['wine'][3], results['cancer'][3])
        write_check_scores_info(writer, "svm-100000-train", 0.8, results['iris'][4], results['wine'][4], results['cancer'][4])
        write_check_scores_info(writer, "svm-100000-test", 0.2, results['iris'][5], results['wine'][5], results['cancer'][5])
        write_check_scores_info(writer, "svm-0.2-train", 0.8, results['iris'][6], results['wine'][6], results['cancer'][6])
        write_check_scores_info(writer, "svm-0.2-test", 0.2, results['iris'][7], results['wine'][7], results['cancer'][7])
        write_check_scores_info(writer, "mlp-10-train", 0.8, results['iris'][8], results['wine'][8], results['cancer'][8])
        write_check_scores_info(writer, "mlp-10-test", 0.2, results['iris'][9], results['wine'][9], results['cancer'][9])
        write_check_scores_info(writer, "mlp-50-train", 0.8, results['iris'][10], results['wine'][10], results['cancer'][10])
        write_check_scores_info(writer, "mlp-50-test", 0.2, results['iris'][11], results['wine'][11], results['cancer'][11])
