
import numpy as np

from rbf_pum.geometry import sample_disk
from rbf_pum.vector_fields import field_loop
from rbf_pum.patches import (
    hexagonal_grid,
    filter_centers,
    construct_patches
)
from rbf_pum.rbf_pum_method import (
    solve_local_coefficients,
    compute_glue_points,
    compute_potential_shifts,
    interpolant_divfree_pu
)
from rbf_pum.kernels import first_cubic, second_cubic
from rbf_pum.weight_functions import wendland
from rbf_pum.divergence_fcts import divergence_divfree_pu


def test_div_free_rbf_pum_independent_points():

    np.random.seed(42)

    # 1. Generate interpolation nodes
    points = sample_disk(R=1, n=300)
    B_values = np.array([field_loop(x) for x in points])

    # 2. Construct patches
    H = 0.4
    delta = 0.5
    bounds = (-1, 1, -1, 1)

    centers = hexagonal_grid(bounds, H)
    centers = filter_centers(
        centers,
        lambda x: np.linalg.norm(x) <= 1
    )

    patches = construct_patches(points, centers, H, delta)

    # 3. Solve local RBF systems
    local_coefficients = solve_local_coefficients(
        patches,
        B_values,
        first_cubic,
        second_cubic,
        epsilon=1
    )

    # 4. Calculate glue points and potential shifts
    glue_points = compute_glue_points(patches)

    shifts = compute_potential_shifts(
        patches,
        local_coefficients,
        glue_points,
        first_cubic,
        epsilon=1
    )

    # 5. Generate independent evaluation points
    test_points = sample_disk(R=1, n=500)

    errors = []
    divergences = []

    for x in test_points:

        # Interpolated magnetic field
        B_approx = interpolant_divfree_pu(
            x,
            patches,
            local_coefficients,
            shifts,
            wendland,
            first_cubic,
            epsilon=1
        )

        # Exact magnetic field
        B_exact = field_loop(x)

        errors.append(np.linalg.norm(B_approx - B_exact))

        # Numerical divergence
        div = divergence_divfree_pu(
            x,
            patches,
            local_coefficients,
            shifts,
            wendland,
            first_cubic,
            epsilon=1,
            d=1e-4
        )

        divergences.append(abs(div))

    # 6. Print results
    print("\nRBF-PUM independent evaluation results:")
    print("Number of interpolation nodes:", len(points))
    print("Number of evaluation points:", len(test_points))
    print("Number of patches:", len(patches))
    print("Number of glue points:", len(glue_points))

    print("\nInterpolation error:")
    print("Mean:", np.mean(errors))
    print("Maximum:", np.max(errors))

    print("\nAbsolute divergence:")
    print("Mean:", np.mean(divergences))
    print("Maximum:", np.max(divergences))

    # 7. Basic numerical checks
    assert np.all(np.isfinite(errors))
    assert np.all(np.isfinite(divergences))
