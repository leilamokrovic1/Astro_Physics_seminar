# similar as RBF kernel, just compactly supported
import numpy as np

def wendland(r):
    if r>= 1:
        return 0
    return (1 - r)**4 * (4*r + 1)
    

def polynomial(r, q= 3):
    if r>=1:
        return 0
    return (1 - r**2)**q

# weights of the patches
def compute_weights(x, points, h, weight_function):
    '''Computes weight of every point'''
    weights = np.zeros(len(points))
    if h<=0:
        raise ValueError('plug in h > 0')

    for j in range(len(points)):
        dist = np.linalg.norm(x - points[j])
        r = dist/h

        weights[j] = weight_function(r) # if r> 1 ---> 0
    return weights

def normalize_weights(weights):
    '''Function normalizes weights, so their sum is 1.'''
    total = np.sum(weights)

    if total <= 0:
        raise ValueError('sth is wrong')

    return weights/total


## SIMILAR functions just for the rbf-pu method...TODO
def compute_patch_weights(x, patches, weight_function):
    weights = np.zeros(len(patches))

    for i, patch in enumerate(patches):
        center = patch["center"]
        radius = patch["radius"]

        r = np.linalg.norm(x - center) / radius

        weights[i] = weight_function(r)

    return weights

def weights_normalization(weights):
    total = np.sum(weights)

    if total <= 0:
        raise ValueError("No patch covers the evaluation point.")

    return weights / total



