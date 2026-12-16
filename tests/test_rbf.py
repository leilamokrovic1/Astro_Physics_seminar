import numpy as np
import pandas as pd
from rbf_pum.kernels import *
from rbf_pum.div_free_rbf_inter import interpolation_matrix, interpolant, solve_coefficients
from rbf_pum.geometry import *
from rbf_pum.vector_fields import *
from rbf_pum.kernels import div_free_kernel
from rbf_pum.divergence_fcts import divergence_divfree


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



def test_kernel_divergence():

    # Fixed source point
    y = np.array([0.2, 0.1])

    # Evaluation points (keep them away from y)
    test_points = [
        np.array([0.5, 0.3]),
        np.array([-0.4, 0.2]),
        np.array([0.1, -0.5]),
        np.array([0.7, -0.3])
    ]

    d = 1e-5

    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])

    for x in test_points:

        # Evaluate kernel at shifted points
        Phi_x1_plus = div_free_kernel(
            x + d*e1, y, first_cubic, second_cubic, 1
        )
        Phi_x1_minus = div_free_kernel(
            x - d*e1, y, first_cubic, second_cubic, 1
        )

        Phi_x2_plus = div_free_kernel(
            x + d*e2, y, first_cubic, second_cubic, 1
        )
        Phi_x2_minus = div_free_kernel(
            x - d*e2, y, first_cubic, second_cubic, 1
        )

        # Divergence of each column of the matrix-valued kernel
        div = (
            (Phi_x1_plus[0, :] - Phi_x1_minus[0, :]) / (2*d)
            +
            (Phi_x2_plus[1, :] - Phi_x2_minus[1, :]) / (2*d)
        )

        print(f"x = {x}, divergence = {div}")

        assert np.linalg.norm(div) < 1e-6



def test_divergence_regions():

    # Parameters
    N = 200
    epsilon = 1
    R = 0.3

    # Generate interpolation nodes
    points = sample_box(0.8, 0.4, N)
    values = np.array([field_loop(x) for x in points])

    # Compute RBF coefficients
    coeffs = solve_coefficients(
        points,
        values,
        first_cubic,
        second_cubic,
        epsilon
    )

    # Generate independent test points
    test_points = sample_box(0.8, 0.4, 500)

    # Distance of each test point from origin
    r = np.linalg.norm(test_points, axis=1)

    # Separate interior and exterior points
    interior = test_points[r < 0.25]
    exterior = test_points[r > 0.35]

    # Calculate divergence in each region
    def calculate_divergence(region):

        divergences = []

        for x in region:
            div = divergence_divfree(
                x,
                points,
                coeffs,
                first_cubic,
                second_cubic,
                epsilon,
                d=1e-4
            )

            divergences.append(abs(div))

        divergences = np.array(divergences)

        print("Number of points:", len(region))
        print("Mean absolute divergence:", np.mean(divergences))
        print("Maximum absolute divergence:", np.max(divergences))

    print("\n--- INTERIOR ---")
    calculate_divergence(interior)

    print("\n--- EXTERIOR ---")
    calculate_divergence(exterior)




def test_divergence_regions():

    # Parameters
    N = 300
    M = 500
    epsilon = 1
    d = 1e-4

    # Generate interpolation nodes
    interpolation_nodes = sample_box(0.8, 0.4, N)
    values = np.array([field_loop(x) for x in interpolation_nodes])

    # Solve interpolation system
    coeffs = solve_coefficients(
        interpolation_nodes,
        values,
        first_cubic,
        second_cubic,
        epsilon
    )

    # Generate independent test points
    test_points = sample_box(0.8, 0.4, M)

    # Calculate divergence at every test point
    divergences = []

    for x in test_points:
        div = divergence_divfree(
            x,
            interpolation_nodes,
            coeffs,
            first_cubic,
            second_cubic,
            epsilon,
            d
        )
        divergences.append(abs(div))

    divergences = np.array(divergences)

    # Distance from origin
    r = np.linalg.norm(test_points, axis=1)

    # Define regions
    regions = {
        "Interior (r < 0.25)": r < 0.25,
        "Boundary (0.25 <= r <= 0.35)": (r >= 0.25) & (r <= 0.35),
        "Exterior (r > 0.35)": r > 0.35
    }

    # Print results
    for name, mask in regions.items():

        div_region = divergences[mask]

        print(f"\n--- {name} ---")
        print("Number of points:", len(div_region))

        if len(div_region) > 0:
            print("Mean absolute divergence:", np.mean(div_region))
            print("Maximum absolute divergence:", np.max(div_region))



