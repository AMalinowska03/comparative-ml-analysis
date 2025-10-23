from sklearn.cluster import KMeans

from .clustering import (ClusteringModel)

KMEANS_CLUSTER_RANGE = range(2, 10)


class KMeansClustering(ClusteringModel):

    def __init__(self, range=None):
        if range is None:
            range = KMEANS_CLUSTER_RANGE
        self.range = range

    def _x_axis_range(self):
        return self.range

    def _make_model(self, x):
        return KMeans(n_clusters=x, random_state=42)
