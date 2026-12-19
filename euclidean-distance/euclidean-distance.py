import numpy as np

def euclidean_distance(x: list, y: list) -> float:
    """
    Returns the Euclidean distance as a Python float.
    """
    
    X = np.asarray(x, dtype=np.float64)
    Y = np.asarray(y, dtype=np.float64)

    return float(np.linalg.norm(X - Y))