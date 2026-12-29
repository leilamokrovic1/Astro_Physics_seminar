import numpy as np
from rbf_pum.div_free_rbf_inter import *
from rbf_pum.weight_functions import compute_patch_weights, weights_normalization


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


def local_potential(x, points, coeffs, kernel_first, epsilon=1):
    '''Constructs a (local) potential.'''
    potential = 0
    matrix_Q = np.array([[0, -1], [1, 0]])

    for i in range(len(points)):
        x_i = points[i]
        grad = scalar_kernel_gradient(x, x_i, kernel_first, epsilon)
        c_i = coeffs[i]

        potential += grad @ matrix_Q @ c_i

    return potential

## potential shifts
def compute_glue_points(patches):
    '''Determines glue points (centers of patch intersections)'''
    glue_points = []

    for i in range(len(patches)):
        for j in range(i + 1, len(patches)):
            center_i = patches[i]["center"]
            center_j = patches[j]["center"]

            radius_i = patches[i]["radius"]
            radius_j = patches[j]["radius"]

            distance = np.linalg.norm(center_i - center_j)

            if distance < radius_i + radius_j:
                x_bar = (
                    radius_j * center_i + radius_i * center_j
                ) / (radius_i + radius_j)

                glue_points.append((i, j, x_bar))

    return glue_points

def compute_potential_shifts(patches, local_coefficients, glue_points, kernel_first, epsilon=1):
    '''Solves the system Pb = c, to find the potential shifts b_i'''
    M = len(patches)
    n_glue = len(glue_points)

    P = np.zeros((n_glue, M))
    c = np.zeros(n_glue)

    for k, (i, j, x_bar) in enumerate(glue_points):

        P[k, i] = 1
        P[k, j] = -1

        psi_i = local_potential(
            x_bar,
            patches[i]["points"],
            local_coefficients[i],
            kernel_first,
            epsilon
        )

        psi_j = local_potential(
            x_bar,
            patches[j]["points"],
            local_coefficients[j],
            kernel_first,
            epsilon
        )

        c[k] = psi_j - psi_i

    P_reduced = P[:, 1:]

    b_reduced, *_ = np.linalg.lstsq(P_reduced, c, rcond=None)

    b = np.zeros(M)
    b[1:] = b_reduced

    return b


def global_potential(x, patches, local_coefficients, shifts, weight_function, kernel_first, epsilon=1):
    weights = compute_patch_weights(x, patches, weight_function)
    weights= weights_normalization(weights)

    potential = 0

    for i, patch in enumerate(patches):
        psi = local_potential(x, 
                              patch['points'],
                              local_coefficients[i],
                              kernel_first,
                              epsilon)
        psi_tilda = psi + shifts[i]

        potential += weights[i]*psi_tilda

    return potential

def interpolant_divfree_pu(x, patches, local_coefficients, shifts,
                weight_function, kernel_first, epsilon=1, h=1e-5):

    def f(y):
        return global_potential(
            y, patches, local_coefficients,
            shifts, weight_function, kernel_first, epsilon
        )

    grad = np.zeros(2)

    for k in range(2):
        e = np.zeros(2)
        e[k] = h

        grad[k] = (f(x + e) - f(x - e)) / (2*h)

    Q = np.array([
        [0, -1],
        [1,  0]
    ])

    return Q @ grad