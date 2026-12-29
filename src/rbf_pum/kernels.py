import numpy as np

## usually used kernels



# IMQ scalar kernel
def imq(r, epsilon=1):
    return 1 / np.sqrt(1 + (epsilon*r)**2)


# first derivative of IMQ scalar kernel
def imq_first(r, epsilon=1):
    return -(epsilon**2 * r) / (1 + (epsilon*r)**2)**(3/2)


# second derivative of IMQ scalar kernel
def imq_second(r, epsilon=1):
    return (epsilon**2) * (2*(epsilon**2)*(r**2) - 1) / \
           np.sqrt((1 + (epsilon*r)**2)**5)


#matern scalar kernel
def matern(r, epsilon=1):
    c = r * epsilon
    return np.exp(-c) * (
        1 + c + (3/7)*c**2 + (2/21)*c**3 + (1/105)*c**4
    )


# first derivative of Matern scalar kernel
def matern_first(r, epsilon=1):
    c = r * epsilon
    return -(epsilon / 105) * np.exp(-c) * (
        15*c + 15*c**2 + 6*c**3 + c**4
    )


# second derivative of Matern scalar kernel
def matern_second(r, epsilon=1):
    c = r * epsilon
    return (epsilon**2 / 105) * np.exp(-c) * (
        -15 - 15*c - 3*c**2 + 2*c**3 + c**4
    )

# linear and its first and second derivative
def linear(r, epsilon= 1):
    return -r

def first_linear(r, epsilon=1):
    return -1

def second_linear(r, epsilon=1):
    return 0



# cubic and ist first and secon derivative
def cubic(r, epsilon=1):
    return r**3

def first_cubic(r, epsilon=1):
    return 3*r**2

def second_cubic(r, epsilon=1):
    return 6*r



# quintic and its first and second derivative
def quintic(r, epsilon=1):
    return -r**5

def first_quintic(r, epsilon=1):
    return -5*r**4

def second_quintic(r, epsilon=1):
    return -20*r**3



# multiquadric and its first and second derivative

def multiquadric(r, epsilon=1):
    return -np.sqrt(1 + r**2)

def first_multiquadric(r, epsilon=1):
    return -r / np.sqrt(1 + r**2)

def second_multiquadric(r, epsilon=1):
    return - 1 / (1 + r**2)**(3/2)



# inverse quadric and its first and second derivative
def inverse_quadric(r, epsilon=1):
    return 1/(1 + r**2)

def first_inverse_quadric(r, epsilon=1):
    return -2*r / ((1+ r**2)**2)

def second_inverse_quadric(r, epsilon=1):
    return 2*(3*r**2 -1) / ((1 + r**2)**3)



# qaussian and its first and second derivative
def gaussian(r, epsilon=1):
    return np.exp(-r**2)

def first_gaussian(r, epsilon=1):
    return -2*r*np.exp(-r**2)

def second_gaussian(r, epsilon=1):
    return 2*np.exp(-r**2)*(2*r**2 -1)


def wendland(r, epsilon=1):
    s = epsilon * r

    if s >= 1:
        return 0.0

    return (1-s)**4 * (4*s+1)


def wendland_first(r, epsilon=1):
    s = epsilon * r

    if s >= 1:
        return 0.0

    return -20 * epsilon**2 * r * (1-s)**3


def wendland_second(r, epsilon=1):
    s = epsilon * r

    if s >= 1:
        return 0.0

    return -20 * epsilon**2 * (1-s)**2 * (1-4*s)

## construction of a div-free kernel
# Hessian matrix
def radial_hessian(x, y, kernel_first, kernel_second, epsilon=1):
    z = np.subtract(x, y)
    r = np.linalg.norm(z)
    o1 = kernel_first(r, epsilon)
    o2 = kernel_second(r, epsilon)
    if np.isclose(r, 0):
        return o2 * np.eye(2)
    
    I = np.eye(2)
    return (o1/r)* I + (o2 -o1/r)* np.outer(z, z)/r**2



# laplacian of a radial function multiplied with the identity matrix
def diag_radial_laplacian(x, y, kernel_first, kernel_second, epsilon=1):
    z = np.subtract(x, y)
    r= np.linalg.norm(z)
    o1 = kernel_first(r, epsilon)
    o2 = kernel_second(r, epsilon)
    I = np.eye(2)

    if np.isclose(r, 0):
        return 2*o2*I
    
    return (o2 + o1/r) *I

# div free rbf kernel in 2d, used for 2-dimensional vector fields
def div_free_kernel(x, y, kernel_first, kernel_second, epsilon=1):
    H = radial_hessian(x, y, kernel_first, kernel_second, epsilon)
    L = diag_radial_laplacian(x, y, kernel_first, kernel_second, epsilon)

    return -L + H


