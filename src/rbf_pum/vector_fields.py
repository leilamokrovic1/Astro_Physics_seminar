import numpy as np


# The MHD field loop advection test
def field_loop(v, A0 = 10e-3, R= 0.3):
    '''This function should accept points from the domain [-1, 1] x [-0.5, 0.5]'''
    x, y = v
    r = np.sqrt(x**2 + y**2)

    if 0<= r <= R: 
        Bx = -(A0*y)/r # is div free
        By = (A0*x)/r
        B = np.array([Bx, By])
        return B

    return np.zeros(2)

# simple test field
def field_trig_div_free(x):
    return np.array([
        np.sin(x[0]) * np.cos(x[1]),
        -np.cos(x[0]) * np.sin(x[1]),
        0
    ])
     