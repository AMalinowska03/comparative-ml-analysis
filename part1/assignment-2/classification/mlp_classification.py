import copy

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neural_network import MLPClassifier

from .classification import (ClassificationModel)

MPL_RANGE = range(2, 63, 4)


class MLPClassification(ClassificationModel):

    def __init__(self, property=None, range=None):
        if property is None:
            self.property = "relu"
        if range is None:
            range = MPL_RANGE
        self.property = property
        self.range = range

    def calculate_predictions_with_scores(self, X_train, y_train, X_test, y_test, epoch_mode=False, hls=None):
        """
        Oblicza predykcje i dokładności dla zestawów treningowych i testowych.

        Args:
            X_train (array-like): Dane wejściowe dla zestawu treningowego.
            y_train (array-like): Etykiety dla zestawu treningowego.
            X_test (array-like): Dane wejściowe dla zestawu testowego.
            y_test (array-like): Etykiety dla zestawu testowego.
            epoch_mode (bool, optional): Flaga określająca, czy użyć trybu epok. Domyślnie False.
            hls (int, optional): Liczba neuronów w warstwach ukrytych w trybie epok. Wymagane, jeśli `epoch_mode=True`.

        Returns:
            tuple: Zawiera:
                - train_predictions (ndarray): Lista predykcji dla zestawu treningowego.
                - test_predictions (ndarray): Lista predykcji dla zestawu testowego.
                - train_scores (ndarray): Dokładności dla zestawu treningowego.
                - test_scores (ndarray): Dokładności dla zestawu testowego.
        """
        if epoch_mode:
            if hls is None:
                raise ValueError("Hidden layer size (hls) must be provided for epoch mode.")
            return self._calculate_epoch_predictions_with_scores(hls, X_train, y_train, X_test, y_test)
        else:
            return super().calculate_predictions_with_scores(X_train, y_train, X_test, y_test)

    def _calculate_epoch_predictions_with_scores(self, hls, X_train, y_train, X_test, y_test):
        """
        Oblicza predykcje i dokładności w trybie epok.

        Args:
            hls (int): Liczba neuronów w warstwach ukrytych.
            X_train (array-like): Dane wejściowe dla zestawu treningowego.
            y_train (array-like): Etykiety dla zestawu treningowego.
            X_test (array-like): Dane wejściowe dla zestawu testowego.
            y_test (array-like): Etykiety dla zestawu testowego.

        Returns:
            tuple: Zawiera:
                - train_predictions (ndarray): Lista predykcji dla zestawu treningowego.
                - test_predictions (ndarray): Lista predykcji dla zestawu testowego.
                - train_scores (ndarray): Dokładności dla zestawu treningowego.
                - test_scores (ndarray): Dokładności dla zestawu testowego.
        """
        train_predictions = []
        test_predictions = []
        train_scores = []
        test_scores = []
        best_test_accuracy = 0
        classes = np.unique(y_train)
        model = self._make_model(hls) # Initialize with best hidden layer size

        x_range = list(self._x_axis_range())
        for epoch in x_range:
            print(f"Calculating predictions & scores for epoch {epoch}...")

            if epoch == x_range[0]:
                model.partial_fit(X_train, y_train, classes=classes) # Docs say that partial_fit with classes provided should be used for the first fit
            else:
                model.partial_fit(X_train, y_train)

            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)

            train_score = round(accuracy_score(y_train, y_pred_train), 5)
            test_score = round(accuracy_score(y_test, y_pred_test), 5)

            train_scores.append(train_score)
            test_scores.append(test_score)

            # Optimization for deep coping only when the accuracy increased or at the first or last epoch
            test_accuracy_increased, best_test_accuracy = self._accuracy_check(test_score, best_test_accuracy)
            should_persist_model = (test_accuracy_increased or epoch == x_range[0] or epoch == x_range[-1])
            persisted_model = copy.deepcopy(model) if should_persist_model else None

            train_predictions.append([epoch, y_pred_train, persisted_model])
            test_predictions.append([epoch, y_pred_test, persisted_model])

            print(f"Calculating predictions & scores for epoch {epoch}... Done")

        return (np.array(train_predictions, dtype=object),
                np.array(test_predictions, dtype=object),
                np.array(train_scores),
                np.array(test_scores))

    def _accuracy_check(self, current_accuracy, best_accuracy):
        """
        Sprawdza, czy bieżąca dokładność jest lepsza od najlepszej dotychczasowej.

        Args:
            current_accuracy (float): Bieżąca dokładność.
            best_accuracy (float): Najlepsza dotychczasowa dokładność.

        Returns:
            tuple: Zawiera:
                - bool: Czy bieżąca dokładność jest lepsza.
                - float: Zaktualizowana najlepsza dokładność.
        """
        if current_accuracy > best_accuracy:
            return True, current_accuracy
        return False, best_accuracy

    def _x_axis_range(self):
        return self.range

    def _make_model(self, x):
        return MLPClassifier(hidden_layer_sizes=(x,), activation=self.property, max_iter=100000, tol=0,
                             n_iter_no_change=100000, solver='sgd')
