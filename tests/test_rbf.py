import numpy as np
import pandas as pd
from rbf_pum.kernels import *
from rbf_pum.div_free_rbf_inter import interpolation_matrix, interpolant, solve_coefficients
from rbf_pum.geometry import *
from rbf_pum.vector_fields import *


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

def test_interpolant_on_disk():
    points = sample_disk(2, 200)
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

def test_interpolant_on_box():
    points = sample_box(1 ,0.5,200)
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


def test_interpolant_on_field_loop():
    points = sample_box(0.8 ,0.4, 200)
    values = np.array([field_loop(x) for x in points])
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
        exact = field_loop(points[j])
        
        assert np.allclose(s, exact)


def test_interpolation_at_nodes():

    N = 200
    epsilon = 1
    points = sample_box(1, 0.5, N)
    values = np.array([field_loop(x) for x in points])
    coeffs = solve_coefficients(
        points,
        values,
        first_cubic,
        second_cubic,
        epsilon
    )

    errors = []

    for i in range(N):
        s = interpolant(
            points[i],
            points,
            coeffs,
            first_cubic,
            second_cubic,
            epsilon
        )

        error = np.linalg.norm(s - values[i])
        errors.append(error)

    
    errors = np.array(errors)

    print("Maximum nodal error:", np.max(errors))
    print("Mean nodal error:", np.mean(errors))

    # interpolation accuracy
    assert np.max(errors) < 1e-8