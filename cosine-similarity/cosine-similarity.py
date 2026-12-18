import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """

    A = np.asarray(a, dtype=np.float64)
    B = np.asarray(b, dtype=np.float64)
    A_norm = np.linalg.norm(A, ord=2)
    B_norm = np.linalg.norm(B, ord=2)
    if A_norm == 0 or B_norm == 0:
        return 0.0
    return np.dot(A, B) / (A_norm * B_norm)
    