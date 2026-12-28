import numpy as np
from mathutils import Vector
from numpy.testing import assert_allclose
from types import SimpleNamespace
from ..shared.geometry import closest_point_on_tris_barycentric
from ..ydr.cloth_char import cloth_char_get_mesh_to_cloth_bindings

# Two quads folded 90 degrees along the Z axis, away from the origin like the hair of a ped is
FOLD_VERTS = [(0.1, 0.0, 0.6), (0.1, 0.1, 0.6), (0.0, 0.1, 0.6), (0.1, 0.0, 0.7), (0.1, 0.1, 0.7), (0.0, 0.1, 0.7)]
FOLD_INDICES = [0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4]


def bind(verts, normals, max_distance=None):
    cloth = SimpleNamespace(controller=SimpleNamespace(
        vertices=[Vector(v) for v in FOLD_VERTS],
        indices=FOLD_INDICES,
    ))
    return cloth_char_get_mesh_to_cloth_bindings(
        cloth, np.array(verts, dtype=np.float32), np.array(normals, dtype=np.float32), max_distance
    )


def decode_normals(indices):
    """Vertex normals as calculated by the cloth vertex shaders."""
    cloth_verts = np.array(FOLD_VERTS)
    a, b, c = cloth_verts[indices[:, 1]], cloth_verts[indices[:, 0]], cloth_verts[indices[:, 3]]
    normals = np.cross(c - b, a - b)
    return normals / np.linalg.norm(normals, axis=1, keepdims=True)


def decode(weights, indices):
    """Vertex positions as calculated by the cloth vertex shaders."""
    cloth_verts = np.array(FOLD_VERTS)
    a, b, c = cloth_verts[indices[:, 1]], cloth_verts[indices[:, 0]], cloth_verts[indices[:, 3]]
    normals = decode_normals(indices)
    return a * weights[:, 0:1] + b * weights[:, 1:2] + c * weights[:, 2:3] - normals * (weights[:, 3:4] - 0.5) * 0.1


def test_cloth_char_binding_inside_triangle():
    verts = [(0.11, 0.03, 0.62), (0.09, 0.03, 0.68), (0.04, 0.12, 0.65)]
    weights, indices, errors = bind(verts, [(1, 0, 0), (1, 0, 0), (0, 1, 0)])
    assert not errors
    assert_allclose(decode(weights, indices), verts, atol=1e-4)


def test_cloth_char_binding_slightly_outside_triangle_has_normalized_weights():
    # Within the leeway of the projection check
    weights, indices, errors = bind([(0.1, 0.05, 0.598)], [(1, 0, 0)])
    assert not errors
    assert_allclose(weights[:, :3].sum(axis=1), 1.0, atol=1e-5)
    assert np.linalg.norm(decode(weights, indices) - (0.1, 0.05, 0.598), axis=1).max() < 0.005


def test_cloth_char_binding_over_fold_and_past_border():
    verts = [(0.12, 0.12, 0.65), (0.105, -0.01, 0.65)]
    weights, indices, errors = bind(verts, [(1, 1, 0), (1, 0, 0)])
    assert not errors
    assert_allclose(weights[:, :3].sum(axis=1), 1.0, atol=1e-5)
    assert np.linalg.norm(decode(weights, indices) - verts, axis=1).max() < 0.021


def test_cloth_char_binding_too_far_reports_error_with_valid_weights():
    weights, indices, errors = bind([(0.5, 0.5, 1.5)], [(1, 0, 0)])
    assert len(errors) == 1
    assert_allclose(weights[:, :3].sum(axis=1), 1.0, atol=1e-5)
    assert (indices[:, [0, 1, 3]] < len(FOLD_VERTS)).all()


def test_closest_point_on_tris_barycentric():
    v0, v1, v2 = (np.array([v]) for v in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
    for point, expected in (
        ((0.25, 0.25, 1.0), (0.5, 0.25, 0.25)),  # inside
        ((0.5, -1.0, 0.0), (0.5, 0.5, 0.0)),     # edge
        ((2.0, -1.0, 0.0), (0.0, 1.0, 0.0)),     # corner
    ):
        assert_allclose(closest_point_on_tris_barycentric(np.array(point), v0, v1, v2)[0], expected, atol=1e-6)


def test_closest_point_on_tris_barycentric_degenerate():
    v0, v1, v2 = (np.array([v]) for v in ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 0.0)))
    weights = closest_point_on_tris_barycentric(np.array((0.5, 1.0, 0.0)), v0, v1, v2)
    assert np.isfinite(weights).all()
    assert_allclose(weights.sum(), 1.0)


def test_cloth_char_binding_max_distance():
    verts, normals = [(0.13, 0.03, 0.62)], [(1, 0, 0)]
    assert not bind(verts, normals)[2]
    assert len(bind(verts, normals, max_distance=0.02)[2]) == 1


def test_cloth_char_binding_normal_faces_same_way_as_vertex():
    # Same positions with opposite normals, like both sides of a hair card. Neither may depend on where the origin is
    verts = [(0.11, 0.03, 0.62), (0.11, 0.03, 0.62), (0.09, 0.03, 0.68), (0.09, 0.03, 0.68)]
    normals = [(1, 0, 0), (-1, 0, 0), (0.1, -0.9, 0), (-0.1, -0.9, 0)]
    weights, indices, errors = bind(verts, normals)
    assert not errors
    assert (np.sum(decode_normals(indices) * normals, axis=1) > 0.0).all()
    assert_allclose(decode(weights, indices), verts, atol=1e-4)
