
# import numpy as np

# from rbf_pum.geometry import sample_box
# from rbf_pum.vector_fields import field_loop
# from rbf_pum.kernels import first_cubic, second_cubic
# from rbf_pum.div_free_rbf_inter import solve_coefficients, interpolant
# from rbf_pum.divergence_fcts import divergence_divfree


# # 1. Parameters
# N = 300
# M = 500
# epsilon = 1
# d = 1e-4

# np.random.seed(42)


# # 2. Generate interpolation nodes
# interpolation_nodes = sample_box(0.8, 0.4, N)

# values_inter_nodes = np.array([
#     field_loop(x) for x in interpolation_nodes
# ])


# # 3. Solve interpolation system
# coeffs = solve_coefficients(
#     interpolation_nodes,
#     values_inter_nodes,
#     first_cubic,
#     second_cubic,
#     epsilon
# )


# # 4. Generate independent test points
# test_points = sample_box(0.8, 0.4, M)

# test_values = np.array([
#     field_loop(x) for x in test_points
# ])


# # 5. Calculate interpolation error and divergence
# error_norms = []
# divergences = []

# for i, x in enumerate(test_points):

#     # Evaluate interpolant
#     s = interpolant(
#         x,
#         interpolation_nodes,
#         coeffs,
#         first_cubic,
#         second_cubic,
#         epsilon
#     )

#     # Interpolation error
#     error = np.linalg.norm(test_values[i] - s)
#     error_norms.append(error)

#     # Numerical divergence
#     div = divergence_divfree(
#         x,
#         interpolation_nodes,
#         coeffs,
#         first_cubic,
#         second_cubic,
#         epsilon,
#         d
#     )

#     divergences.append(abs(div))


# # 6. Convert to NumPy arrays
# error_norms = np.array(error_norms)
# divergences = np.array(divergences)


# # 7. Print overall results
# print("========== RBF RESULTS ==========")

# print("\nInterpolation error:")
# print("Mean:", np.mean(error_norms))
# print("Maximum:", np.max(error_norms))

# print("\nAbsolute divergence:")
# print("Mean:", np.mean(divergences))
# print("Maximum:", np.max(divergences))
