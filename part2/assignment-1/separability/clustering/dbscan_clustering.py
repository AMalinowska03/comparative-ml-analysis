from sklearn.cluster import DBSCAN

from .clustering import (ClusteringModel)

DBSCAN_EPS_RANGE = [i / 100 for i in range(5, 200, 10)]


class DBSCANClustering(ClusteringModel):

    def __init__(self, range=None):
        if range is None:
            range = DBSCAN_EPS_RANGE
        self.range = range

    def _x_axis_range(self):
        return self.range

    def _make_model(self, x):
        return DBSCAN(eps=x, min_samples=1)
