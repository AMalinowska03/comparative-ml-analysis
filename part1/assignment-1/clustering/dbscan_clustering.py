from sklearn.cluster import DBSCAN

from .clustering import (ClusteringModel)

DBSCAN_EPS_RANGE = [i / 100 for i in range(5, 200, 10)]


class DBSCANClustering(ClusteringModel):
    def __init__(self, alternative_range=None):
        self.alternative_range = alternative_range

    def _x_axis_range(self):
        if self.alternative_range is None:
            return DBSCAN_EPS_RANGE
        else:
            return self.alternative_range

    def _make_model(self, x):
        return DBSCAN(eps=x, min_samples=1)
