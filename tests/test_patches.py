# import numpy as np
# from rbf_pum.patches import *
# from rbf_pum.geometry import *


# def test_select_centers():
#     points = sample_box(1, 0.5, 200)
#     centers = select_centers(points)
#     # default value for step is 20
#     # therefore we should have exactly 200/20 = 10 patch centers
#     assert centers.shape == (10, 2) 


# def test_get_patch_nodes():
#     points = sample_box(1, 0.5, 200)
#     centers = select_centers(points) # 10 patch centers
#     c = centers[6]

#     _, patch_points = get_patch_nodes(c, 0.08, points)
#     for p in patch_points:
#         assert np.linalg.norm(patch_points - c)<= 0.08

# def test_construct_patches():
#     points = sample_disk(3, 200)
#     centers = select_centers(points)
#     _, patches = construct_patches(points, centers, 0.5)

#     for patch in patches:
#         assert len(patch)>0  # every patch is non-empty
#     assert len(patches) == len(centers)

# def test_check_coverage():
#     points = sample_box(4, 4, 400)
#     centers = select_centers(points)
#     patches_indices, _ = construct_patches(points, centers, 4)
#     assert check_coverage(points, patches_indices)== True     