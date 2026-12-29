import numpy as np
import pandas as pd
from rbf_pum.kernels import div_free_kernel

## GLOBAL DIVERGENCE-FREE RBF INTERPOLATION
# auxiliary function A_ij (dimensions 2x2)
def A_ij_block(x_i, x_j, kernel_first, kernel_second, epsilon=1):
    Phi_ij = div_free_kernel(x_i, x_j, kernel_first, kernel_second, epsilon)
    return Phi_ij

# interpolation matrix
def interpolation_matrix(points, kernel_first, kernel_second, epsilon=1):
    n = len(points)
    A= np.zeros((2*n, 2*n))
    for i in range(n):
        x_i = points[i]
        for j in range(n):
            x_j = points[j]
            block = A_ij_block(
                x_i, x_j,
                kernel_first,
                kernel_second,
                epsilon
            )
            A[2*i:2*i+2, 2*j:2*j+2] = block
    return A


# function that solves for coeffs from the interpolation matrix
def solve_coefficients(points, values, kernel_first, kernel_second, epsilon=1):
    n = len(points)
    A = interpolation_matrix(points, kernel_first, kernel_second, epsilon)
    b = values.flatten()

    c = np.linalg.solve(A, b)
    coeff = c.reshape(n, 2)
    return coeff


# interpolant for 2d case
def interpolant(x, points, coeffs, kernel_fisrt, kernel_second, epsilon):
    s = np.zeros(2)
    for j in range(len(points)):
        x_j= points[j]
        Phi_j = div_free_kernel(x, x_j, kernel_fisrt, kernel_second, epsilon)
        s_j = Phi_j @ coeffs[j]
        s += s_j
    return np.array(s)




    



