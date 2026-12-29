import numpy as np
from rbf_pum.div_free_rbf_inter import interpolant
from rbf_pum.shepard_pum import *
from rbf_pum.rbf_pum_method import interpolant_divfree_pu

def divergence_divfree(x, points, coeffs, kernel_first, kernel_second, epsilon, d = 1e-4,):
    '''Numericaly calculated divergence, with the help of central difference approximation.'''
    
    e1 = np.array([1, 0])
    e2 = np.array([0, 1])
  

    [s1_, _] = interpolant(x - d*e1, points, coeffs, kernel_first, kernel_second, epsilon)
    [s1 , _] = interpolant(x + d*e1, points, coeffs, kernel_first, kernel_second, epsilon)

    [_, s2_] = interpolant(x - d*e2, points, coeffs, kernel_first, kernel_second, epsilon)
    [_, s2] = interpolant(x + d*e2, points, coeffs, kernel_first, kernel_second, epsilon)

    
    # central difference approximation
    ds_1 = (s1 - s1_) / (2*d)
    ds_2 = (s2 - s2_) / (2*d)
    

    div = ds_1 + ds_2 
    return div


def divergence_shepard(x, points, B_values, h, weight_function, d= 1e-4):
    '''Numerically calculated divergence (central difference method)'''
    e1 = np.array([1, 0])
    e2 = np.array([0, 1])

    [s1_, _] = shepard_pu_interpolant(x - d*e1, points, B_values, h, weight_function)
    [s1 , _] = shepard_pu_interpolant(x + d*e1, points, B_values, h, weight_function)

    [_, s2_] = shepard_pu_interpolant(x - d*e2, points, B_values, h, weight_function)
    [_ , s2] = shepard_pu_interpolant(x + d*e2, points, B_values, h, weight_function)

    # central difference approximation
    ds_1 = (s1 - s1_) / (2*d)
    ds_2 = (s2 - s2_) / (2*d)
    

    div = ds_1 + ds_2 
    return div


def divergence_divfree_pu(x, patches, local_coefficients, shifts, weight_function, kernel_first, epsilon=1, d=1e-4):
    """Compute the divergence of the RBF-PUM interpolant."""

    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])

    # Derivative of the first component with respect to x
    dB1_dx = (
        interpolant_divfree_pu(
            x + d*e1, patches, local_coefficients, shifts,
            weight_function, kernel_first, epsilon
        )[0]
        -
        interpolant_divfree_pu(
            x - d*e1, patches, local_coefficients, shifts,
            weight_function, kernel_first, epsilon
        )[0]
    ) / (2*d)

    # Derivative of the second component with respect to y
    dB2_dy = (
        interpolant_divfree_pu(
            x + d*e2, patches, local_coefficients, shifts,
            weight_function, kernel_first, epsilon
        )[1]
        -
        interpolant_divfree_pu(
            x - d*e2, patches, local_coefficients, shifts,
            weight_function, kernel_first, epsilon
        )[1]
    ) / (2*d)

    return dB1_dx + dB2_dy



