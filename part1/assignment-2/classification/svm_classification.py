import numpy as np
from sklearn.svm import SVC

from .classification import (ClassificationModel)

SVM_RANGE = np.logspace(-2, 5.8, num=32)


class SVMClassification(ClassificationModel):

    def __init__(self, property=None, range=None):
        if property is None:
            self.property = "rbf"
        if range is None:
            range = SVM_RANGE
        self.property = property
        self.range = range

    def _x_axis_range(self):
        return self.range

    def _make_model(self, x):
        return SVC(C=x, kernel=self.property)
