import numpy as np
from rbf_pum.geometry import *

# disk tests
def test_sample_disk_shape():
    points = sample_disk(1, 100)
    assert points.shape == (100, 2)


def test_sample_disk_inside():
    R = 2
    points = sample_disk(R, 100)

    distances = np.linalg.norm(points, axis= 1)
    assert np.all(distances<=R)

def test_sample_disk_not_identical():
    points = sample_disk(1, 100)
    assert len(np.unique(points, axis= 0)) >1

# box tests
def test_sample_box_shape():
    points = sample_box(1, 0.5, 100)
    assert points.shape == (100, 2)

def test_sample_box_inside():
    a, b = 2, 1
    points = sample_box(a, b, 1000)

    assert np.all(points[:, 0] >= -a)
    assert np.all(points[:, 0] <= a)

    assert np.all(points[:, 1] >= -b)
    assert np.all(points[:, 1] <= b)
