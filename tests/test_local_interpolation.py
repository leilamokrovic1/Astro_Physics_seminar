
import numpy as np

from rbf_pum.geometry import sample_disk
from rbf_pum.patches import hexagonal_grid, filter_centers, construct_patches
from rbf_pum.rbf_pum_method import solve_local_coefficients, interpolant
from rbf_pum.kernels import first_cubic, second_cubic, wendland
from rbf_pum.divergence_fcts import divergence_divfree
from rbf_pum.vector_fields import field_loop


def test_local_interpolation():

    np.random.seed(42)

    # Generate sample points and magnetic field values
    points = sample_disk(R=1, n=300)
    B_values = np.array([field_loop(x) for x in points])

    # Construct patches
    H = 0.4
    delta = 0.5
    bounds = (-1, 1, -1, 1)

    centers = hexagonal_grid(bounds, H)
    centers = filter_centers(
        centers,
        lambda x: np.linalg.norm(x) <= 1
    )

    patches = construct_patches(points, centers, H, delta)

    # Check that every sample point is covered
    covered = set()
    for patch in patches:
        covered.update(patch["indices"])

    assert covered == set(range(len(points)))

    local_coefficients = solve_local_coefficients(
        patches,
        B_values,
        first_cubic,
        second_cubic,
        epsilon=1
    )

    assert len(local_coefficients) == len(patches)

    for i, patch in enumerate(patches):

        local_points = patch["points"]
        local_values = B_values[patch["indices"]]
        coeffs = local_coefficients[i]

        assert coeffs.shape == (len(local_points), 2)
        assert np.all(np.isfinite(coeffs))

        errors = []
        divergences = []

        for j, x in enumerate(local_points):

            # Interpolation error at nodes
            value = interpolant(
                x,
                local_points,
                coeffs,
                first_cubic,
                second_cubic,
                epsilon=1
            )

            errors.append(np.linalg.norm(value - local_values[j]))

            
            div = divergence_divfree(
                x,
                local_points,
                coeffs,
                first_cubic,
                second_cubic,
                epsilon=1,
                d=1e-4
            )

            divergences.append(abs(div))

        print(f"\nPatch {i}:")
        print(f"Number of nodes: {len(local_points)}")
        print(f"Maximum interpolation error: {max(errors):.10e}")
        print(f"Maximum absolute divergence: {max(divergences):.10e}")

        assert max(errors) < 1e-8
        assert max(divergences) < 1e-5


def test_local_interpolation_random_points():

    np.random.seed(123)

    # Generate interpolation nodes
    points = sample_disk(R=1, n=300)
    B_values = np.array([field_loop(x) for x in points])

    # Construct patches
    H = 0.4
    delta = 0.5
    bounds = (-1, 1, -1, 1)

    centers = hexagonal_grid(bounds, H)
    centers = filter_centers(
        centers,
        lambda x: np.linalg.norm(x) <= 1
    )

    patches = construct_patches(points, centers, H, delta)

    # Compute local coefficients
    local_coefficients = solve_local_coefficients(
        patches,
        B_values,
        first_cubic,
        second_cubic,
        epsilon=1
    )

    all_errors = []
    all_divergences = []

    # Test at independent random points
    for i, patch in enumerate(patches):

        local_points = patch["points"]
        coeffs = local_coefficients[i]

        test_points = sample_disk(
            R=patch["radius"],
            n=10
        ) + patch["center"]

        for x in test_points:

            value = interpolant(
                x,
                local_points,
                coeffs,
                first_cubic,
                second_cubic,
                epsilon=1
            )

            exact_value = field_loop(x)

            error = np.linalg.norm(value - exact_value)
            all_errors.append(error)

            div = divergence_divfree(
                x,
                local_points,
                coeffs,
                first_cubic,
                second_cubic,
                epsilon=1,
                d=1e-4
            )

            all_divergences.append(abs(div))

    print("\nIndependent evaluation points:")
    print(f"Number of evaluation points: {len(all_errors)}")
    print(f"Mean interpolation error: {np.mean(all_errors):.6e}")
    print(f"Maximum interpolation error: {np.max(all_errors):.6e}")
    print(f"Mean absolute divergence: {np.mean(all_divergences):.6e}")
    print(f"Maximum absolute divergence: {np.max(all_divergences):.6e}")

    assert np.all(np.isfinite(all_errors))
    assert np.all(np.isfinite(all_divergences))
    assert np.max(all_divergences) < 1e-5
