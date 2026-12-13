# different surfaces on which we interpolate
import numpy as np

def sample_disk(R, n):
    '''Sample n points uniformly by area in a disk ofd radius R.'''
    phi = np.random.uniform(0, 2*np.pi, n)
    r = R * np.sqrt(np.random.uniform(0, 1, n))

    x = r*np.cos(phi)
    y= r*np.sin(phi)

    points = np.column_stack((x, y))
    return points 

def sample_box(a, b, n):
    ''' Sample n points uniformly in [-a, a] x [-b, b].'''
    x = np.random.uniform(-a, a, n)
    y = np.random.uniform(-b, b, n)

    points = np.column_stack((x, y))
    return points
