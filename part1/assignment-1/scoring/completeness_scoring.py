from sklearn.metrics import completeness_score

from .scoring import Scoring

"""
Completeness Scoring weryfikuje czy wszystkie wartości z pojedynczej klasy należą do tego samego klastra.
"""
class CompletenessScoring(Scoring):

    def _score(self, y_true, y_pred):
        return completeness_score(y_true, y_pred)
