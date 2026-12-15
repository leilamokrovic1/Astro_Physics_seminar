import numpy as np
from rbf_pum.weight_functions import *
from rbf_pum.geometry import *
from rbf_pum.vector_fields import *


# tests if the functions returns all of the weights and
#if the sum of the normalized weights is equal to 1
def test_compute_weights():
    points = sample_box(1, 0.5, 50)
    x = points[3]

    h= 0.1
    weights = compute_weights(x, points, h, wendland)
    total = np.sum(weights)
    rel_weights = weights/ total
    sum_rel_weights = np.sum(rel_weights)

    assert weights.shape == (50,)
    assert np.isclose(sum_rel_weights, 1)

# again tests if the sum of the weights is 1
def test_normalize_weights():
    points = sample_box(1, 0.5, 50)
    x = points[3]
  

    h = 0.4
    weights = compute_weights(x, points, h, polynomial)
    normalized_w = normalize_weights(weights)
    assert np.isclose(np.sum(normalized_w),1)


 