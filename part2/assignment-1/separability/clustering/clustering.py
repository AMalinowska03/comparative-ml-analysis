from abc import ABC, abstractmethod

import numpy as np


class ClusteringModel(ABC):

    def calculate_predictions(self, X):
        predictions = []

        for x in self._x_axis_range():
            model = self._make_model(x)
            cluster_predictions = model.fit_predict(X)
            unique_clusters = len(set(cluster_predictions))
            predictions.append([x, cluster_predictions, unique_clusters])

        return np.array(predictions, dtype=object)

    @abstractmethod
    def _x_axis_range(self):
        pass

    @abstractmethod
    def _make_model(self, x):
        pass
