from sklearn.metrics import homogeneity_score

from .scoring import Scoring

"""
Homogeneity Scoring weryfikuje czy każdy z klastrów zawiera tylko elementy pojedynczej klasy.
"""
class HomogeneityScoring(Scoring):

    def _score(self, y_true, y_pred):
        return homogeneity_score(y_true, y_pred)
