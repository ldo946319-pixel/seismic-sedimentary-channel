import numpy as np

from build_delft3d_temporal_process_prior import preserve_deposition


def test_preserve_deposition_removes_newest_then_older_material():
    deposition = np.array([[[2.0]], [[3.0]], [[1.0]]], dtype=np.float32)
    erosion = np.array([[[0.0]], [[1.0]], [[4.0]]], dtype=np.float32)

    preserved = preserve_deposition(deposition, erosion)

    np.testing.assert_allclose(preserved[:, 0, 0], [1.0, 0.0, 0.0])


def test_preserve_deposition_does_not_create_negative_thickness():
    deposition = np.array([[[0.5]], [[0.25]]], dtype=np.float32)
    erosion = np.array([[[2.0]], [[2.0]]], dtype=np.float32)

    preserved = preserve_deposition(deposition, erosion)

    assert np.all(preserved >= 0)
    np.testing.assert_allclose(preserved, 0)
