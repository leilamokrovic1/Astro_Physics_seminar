import numpy as np
import pandas as pd
from rbf_pum.kernels import cubic, first_cubic, second_cubic
from rbf_pum.div_free_rbf_inter import interpolation_matrix, interpolant, solve_coefficients


def test_interpolation_matrix_shape():
    points = [[1,1],
              [-1,2],
              [3, 3],
              [-3.5, 1]]
    A = interpolation_matrix(points, first_cubic, second_cubic, 1)
    assert A.shape==(8,8)


def analytical_field(x):
    """Analytical tangent and divergence-free vector field on S^2."""
    return np.array([
        -x[1],
        x[0]
    ])

def test_interpolant():

    points = np.array([
        [1 / np.sqrt(2), 1 / np.sqrt(2)],
        [2, 3],
        [100, 8]
    ])
    values = np.array([
        analytical_field(x)
        for x in points
    ])
    c = solve_coefficients(points, values, first_cubic, second_cubic, 1)
    for j in range(len(points)):
        s = interpolant(
            points[j],
            points,
            c,
            first_cubic,
            second_cubic,
            1
        )
        exact = analytical_field(points[j])
        assert np.allclose(s, exact)    

