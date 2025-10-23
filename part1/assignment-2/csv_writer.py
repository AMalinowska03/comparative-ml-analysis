import csv


def prepare_csv_file_writer(file):
    writer = csv.writer(file, delimiter=";")
    writer.writerow([
        "run",
        "smallest-train-epoch-acc",
        "smallest-test-epoch-acc",
        "best-train-epoch-acc",
        "best-test-epoch-acc",
        "greatest-train-epoch-acc",
        "greatest-test-epoch-acc",
        "best-epoch-acc-index"
    ])
    return writer

def write_score_info(writer, run, train_scores, test_scores, best_score_idx):
    writer.writerow([
        run,
        train_scores[0],
        test_scores[0],
        train_scores[best_score_idx],
        test_scores[best_score_idx],
        train_scores[-1],
        test_scores[-1],
        best_score_idx + 1
    ])


def prepare_csv_file_writer_for_check(file):
    writer = csv.writer(file, delimiter=";")
    writer.writerow([
        "model",
        "train-size",
        "iris-acc",
        "wine-acc",
        "bcw-acc"
    ])
    return writer
def write_check_scores_info(writer, model, set_size, accuracy_iris, accuracy_wine, accuracy_bcw):
    writer.writerow([model, set_size, accuracy_iris, accuracy_wine, accuracy_bcw])
