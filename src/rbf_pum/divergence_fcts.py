import numpy as np
from rbf_pum.div_free_rbf_inter import interpolant
from rbf_pum.shepard_pum import *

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


