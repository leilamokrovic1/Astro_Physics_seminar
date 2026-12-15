import numpy as np
from rbf_pum.weight_functions import *

def shepard_pu_interpolant(x, points, B_values, h, weight_function):
    weights = compute_weights(x, points, h, weight_function)
    normalized_weights = normalize_weights(weights)

    s = np.zeros(B_values.shape[1])

    for i in range(len(points)):
        s += normalized_weights[i] * B_values[i]

    return s
        


