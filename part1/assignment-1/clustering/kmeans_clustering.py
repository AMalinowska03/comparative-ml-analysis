from sklearn.cluster import KMeans

from .clustering import (ClusteringModel)

KMEANS_CLUSTER_RANGE = range(2, 10)


class KMeansClustering(ClusteringModel):

    def _x_axis_range(self):
        return KMEANS_CLUSTER_RANGE

    def _make_model(self, x):
        return KMeans(n_clusters=x, random_state=42)
