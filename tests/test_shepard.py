import numpy as np
from rbf_pum.shepard_pum import *
from rbf_pum.geometry import *
from rbf_pum.vector_fields import *

def test_shepard_constant_field():
    points = sample_box(1, 0.5, 200)
    x = points[170]

    B_values = np.tile([1.0, 2.0], (len(points), 1))

    s = shepard_pu_interpolant(x, points, B_values, 0.5, wendland)

    assert np.allclose(s, [1.0, 2.0])

def test_shepard_interpolant():
    points = sample_box(1, 0.5, 500)

    x = np.array([0.25, 0.15])  # evaluation pt  not an inter. node

    h = 0.4
    B_values = np.array([field_loop(pt) for pt in points])

    s = shepard_pu_interpolant(x, points, B_values, h, wendland)
    exact = field_loop(x)
    print(np.linalg.norm(s-exact))
    assert np.linalg.norm(s - exact) < 0.01
