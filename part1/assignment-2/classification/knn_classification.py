from sklearn.neighbors import KNeighborsClassifier

from .classification import (ClassificationModel)

KNN_RANGE = range(1, 30)


class KNNClassification(ClassificationModel):

    def __init__(self, range=None):
        if range is None:
            range = KNN_RANGE
        self.range = range

    def _x_axis_range(self):
        return self.range

    def _make_model(self, x):
        return KNeighborsClassifier(n_neighbors=x)
