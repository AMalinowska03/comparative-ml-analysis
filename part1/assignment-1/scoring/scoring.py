from abc import ABC, abstractmethod

import numpy as np


class Scoring(ABC):

    def score(self, input_data, predicted_clusters):
        scores = []

        for pred in predicted_clusters:
            try:
                score = self._score(input_data, pred)
            except ValueError:
                score = np.nan
            scores.append(score)

        return np.array(scores)

    @abstractmethod
    def _score(self, y_true, y_pred):
        pass
