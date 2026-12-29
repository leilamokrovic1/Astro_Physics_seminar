import numpy as np
from rbf_pum.div_free_rbf_inter import *


## RBF-PUM (LOCAL DIV-FREE INTERPOLATION)
def solve_local_coefficients(patches, values, kernel_first, kernel_second, epsilon=1):
    local_coefficients = []

    for patch in patches:
        local_points = patch['points']
        local_values = values[patch['indices']]
        coeffs = solve_coefficients(
            local_points,
            local_values,
            kernel_first, 
            kernel_second,
            epsilon
        )

        local_coefficients.append(coeffs)

    return local_coefficients


## Construction of local potentials
# we need a function that calculates the gradient of the scalar kernel to calculate the (local) potential
 
def scalar_kernel_gradient(x, x_j, kernel_fisrt, epsilon=1):
    '''Calculates the gradient of the scalar kernel with respect to x.'''
    z = x - x_j
    r = np.linalg.norm(z)
    if r == 0:
        return np.zeros(2)
    return kernel_fisrt(r, epsilon)*(z/r)


def local_potential(x, points, coeffs, kernel_first, kernel_second, epsilon=1):
    '''Constructs a (local) potential.'''
    potential = 0
    matrix_Q = np.array([[0, -1], [1, 0]])

    for i in range(len(points)):
        x_i = points[i]
        grad = scalar_kernel_gradient(x, x_i, kernel_first, epsilon)
        c_i = coeffs[i]

        potential += grad @ matrix_Q @ c_i

    return potential

