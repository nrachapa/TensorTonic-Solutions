import numpy as np

def vector_norms(v: list) -> np.ndarray:
    """
    Returns a float64 array containing the L1, L2, and infinity norms.
    """

    v_numpy = np.asarray(v, dtype=float)
    l1 = np.linalg.norm(v_numpy, ord=1)
    l2 = np.linalg.norm(v_numpy, ord=2)
    linf = np.linalg.norm(v_numpy, ord=np.inf)
    return np.array([l1, l2, linf])