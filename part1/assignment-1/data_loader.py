import numpy as np

def load_dataset(path):
    content = np.loadtxt(path, delimiter=";")
    X, y = content[:, :-1], content[:, -1].astype(int)
    return X, y
