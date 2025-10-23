from sklearn.metrics import silhouette_score

from .scoring import Scoring

class SilhouetteScoring(Scoring):
    """
    Silhouette Scoring weryfikuje jak dobrze elementy są podzielone na klastry, poprzez porównanie ich średniej odległości
    od punktów klastra do którego należą, do średniej odległości do punktów najbliższego klastra.
    """
    def _score(self, y_true, y_pred):
        return silhouette_score(y_true, y_pred)
