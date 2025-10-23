from sklearn.metrics import adjusted_rand_score

from .scoring import Scoring

"""
Adjusted Rand Scoring weryfikuje podobieństwo dwóch zbiorów podzielonych na klastry (etykiety prawdziwe, etykiety przewidywane),
na podstawie porównania par punktów, które są klasyfikowane w ten sam sposób lub w różny sposób. 
Zwykły Rand Scoring liczy procent zgodnych par. 
Adjusted Rand Scoring poprawia to, odejmując oczekiwaną wartość Rand Scoringu dla losowych etykiet.
"""
class AdjustedRandScoring(Scoring):

    def _score(self, y_true, y_pred):
        return adjusted_rand_score(y_true, y_pred)
