
import numpy as np
from scipy.spatial import cKDTree


def hexagonal_grid(bounds, H):
    """
    Generate a regular hexagonal lattice of candidate patch centres.

    bounds = (xmin, xmax, ymin, ymax)
    H = horizontal spacing between neighbouring centres.
    """
    xmin, xmax, ymin, ymax = bounds

    dy = np.sqrt(3) * H / 2

    centers = []

    j = 0
    y = ymin

    while y <= ymax + dy:
        offset = (j % 2) * H / 2

        x = xmin + offset

        while x <= xmax + H:
            centers.append([x, y])
            x += H

        y += dy
        j += 1

    return np.array(centers)


def filter_centers(centers, inside_domain):
    """
    Keep only patch centres inside the computational domain.
    """
    return np.array([
        center for center in centers
        if inside_domain(center)
    ])


def construct_patches(points, centers, H, delta=0.5):
    """
    Construct overlapping patches around the given centres.

    Uncovered sample nodes are assigned to their nearest patch
    by enlarging that patch.

    Each patch stores:
        center: patch centre
        radius: patch radius
        indices: indices of local sample nodes
        points: local sample coordinates
    """

    if H <= 0:
        raise ValueError("H must be positive")

    if len(centers) == 0:
        raise ValueError("At least one patch centre is required")

    # Initial patch radii
    initial_radius = (1 + delta) * H / 2
    radii = np.full(len(centers), initial_radius)

    # KD-tree for patch centres
    tree = cKDTree(centers)

    # Check coverage of all sample nodes
    for point in points:

        # Find patch centres within the largest current radius
        candidates = tree.query_ball_point(point, np.max(radii))

        # Check whether at least one patch covers the point
        covered = any(
            np.linalg.norm(point - centers[j]) <= radii[j]
            for j in candidates
        )

        if not covered:
            distance, index = tree.query(point)
            radii[index] = max(
                radii[index],
                distance + 1e-12
            )

   
    patches = []

    for i, center in enumerate(centers):

        distances = np.linalg.norm(points - center, axis=1)

        indices = np.where(distances <= radii[i])[0]

        patches.append({
            "center": center,
            "radius": radii[i],
            "indices": indices,
            "points": points[indices]
        })

    return patches
