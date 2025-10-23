from abc import ABC, abstractmethod

import numpy as np
from sklearn.metrics import accuracy_score


class ClassificationModel(ABC):

    def calculate_predictions_with_scores(self, X_train, y_train, X_test, y_test):
        """
        Oblicza predykcje i dokładności dla zestawów treningowych i testowych.

        Args:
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

        for x in self._x_axis_range():
            print(f"Calculating predictions for param {x}...")
            model = self._make_model(x)
            model.fit(X_train, y_train)

            y_pred_train = model.predict(X_train)
            y_pred_test = model.predict(X_test)
            train_predictions.append([x, y_pred_train, model])
            test_predictions.append([x, y_pred_test, model])

            print(f"Calculating predictions for param {x}... Done")

        train_predictions = np.array(train_predictions, dtype=object)
        test_predictions = np.array(test_predictions, dtype=object)
        return (train_predictions, test_predictions,
                self._score(y_train, train_predictions[:, 1]),
                self._score(y_test, test_predictions[:, 1]))

    def calculate_single_prediction_with_score(self, X_train, y_train, X_test, y_test, property_value):
        """
        Oblicza predykcje dla podanej wartości parametru modelu i dokładności dla zbiorów treningowego i testowego.

        Args:
            X_train (array-like): Dane wejściowe dla zestawu treningowego.
            y_train (array-like): Etykiety dla zestawu treningowego.
            X_test (array-like): Dane wejściowe dla zestawu testowego.
            y_test (array-like): Etykiety dla zestawu testowego.
            property_value (int): Watrość hiperparametru n_neighbours, C lub hls zależnie od modelu.

        Returns:
            tuple: Zawiera:
                - y_pred_train_score (float): Wartość accuracy dla zestawu treningowego.
                - y_pred_test_score (float): Wartość accuracy dla zestawu testowego.
        """""
        model = self._make_model(property_value)
        model.fit(X_train, y_train)

        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
        y_pred_train_score = round(accuracy_score(y_train, y_pred_train), 5)
        y_pred_test_score = round(accuracy_score(y_test, y_pred_test), 5)

        return y_pred_train_score, y_pred_test_score


    def _score(self, y_true, pred):
        return np.array([round(accuracy_score(y_true, y_pred), 5) for y_pred in pred])

    @abstractmethod
    def _x_axis_range(self):
        pass

    @abstractmethod
    def _make_model(self, x):
        pass
