import os
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer

def load_dataset(path):
    if os.path.exists(path):
        content = np.loadtxt(path, delimiter=";")
        X, y = content[:, :-1], content[:, -1].astype(int)
    elif path == "iris":
        data = load_iris()
        X, y = data.data, data.target
    elif path == "wine":
        data = load_wine()
        X, y = data.data, data.target
    elif path == "cancer":
        data = load_breast_cancer()
        X, y = data.data, data.target
    else:
        raise FileNotFoundError(f"File '{path}' does not exist, and the name does not match any built-in dataset.")
    return X, y
