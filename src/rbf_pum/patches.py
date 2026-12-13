import numpy as np

def select_centers(points, step = 20):
    '''Selects patch centers from the interpolation nodes.'''
    return points[::step].copy()

def get_patch_nodes(center, radius, points):
    '''Returns indices and points that are inside the patch with a selected center.'''
    indices = []
    pts_inside_patch = []
    for i in range(len(points)):
        distance = np.linalg.norm(center - points[i])

        if distance <= radius:
            indices.append(i)
            pts_inside_patch.append(points[i])

    return indices, pts_inside_patch


def construct_patches(points, centers, radius):
    '''returns indices and points of every patch.'''
    patches_indices = []
    patches = []

    for c in centers:
        indices, patch_points = get_patch_nodes(c, radius, points)
        patches_indices.append(indices)
        patches.append(patch_points)

    return patches_indices, patches

def check_coverage(points, patches_indices):
    '''Chechs whether every interpolation node belongs to some patch.'''
    covered = np.zeros(len(points), dtype=bool)
    for indices in patches_indices:
        covered[indices]= True
        
    return np.all(covered)




       

    



