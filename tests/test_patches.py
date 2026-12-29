
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

from rbf_pum.geometry import sample_disk
from rbf_pum.patches import (
    hexagonal_grid,
    filter_centers,
    construct_patches,
)


def test_plot_patches():

    # 1. Generate sample nodes inside the unit disk
    R = 1
    np.random.seed(42)
    points = sample_disk(R, 300)

    # 2. Generate hexagonal patch centres
    H = 0.4
    delta = 0.5
    bounds = (-R, R, -R, R)

    centers = hexagonal_grid(bounds, H)

    # Keep only centres inside the disk
    centers = filter_centers(
        centers,
        lambda x: np.linalg.norm(x) <= R
    )

    # 3. Construct patches
    patches = construct_patches(
        points,
        centers,
        H,
        delta
    )

    # 4. Check that every sample node belongs to at least one patch
    for i, point in enumerate(points):

        covered = any(
            i in patch["indices"]
            for patch in patches
        )

        assert covered, f"Sample node {i} is not covered"

    # 5. Check that every patch contains at least one node
    for i, patch in enumerate(patches):

        assert len(patch["indices"]) > 0, (
            f"Patch {i} contains no sample nodes"
        )

    # 6. Print the number of nodes in each patch
    print("\nNumber of nodes in each patch:")

    for i, patch in enumerate(patches):
        print(
            f"Patch {i}: "
            f"{len(patch['indices'])} nodes, "
            f"radius = {patch['radius']:.4f}"
        )

    # 7. Plot the computational domain
    fig, ax = plt.subplots(figsize=(8, 8))

    domain = Circle(
        (0, 0),
        R,
        fill=False,
        color="black",
        linewidth=2
    )
    ax.add_patch(domain)

    # 8. Plot patch boundaries
    for patch in patches:

        circle = Circle(
            patch["center"],
            patch["radius"],
            fill=False,
            edgecolor="gray",
            alpha=0.7
        )

        ax.add_patch(circle)

    # 9. Plot sample nodes
    ax.scatter(
        points[:, 0],
        points[:, 1],
        s=15,
        label="Sample nodes"
    )

    # 10. Plot patch centres
    ax.scatter(
        centers[:, 0],
        centers[:, 1],
        marker="x",
        s=70,
        color="tab:orange",
        label="Patch centres"
    )

    # 11. Plot settings
    ax.set_aspect("equal")
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)

    ax.set_title("Hexagonal patch construction")
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax.legend()
    ax.grid(True)

    plt.show()
