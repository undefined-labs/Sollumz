from bpy.types import (
    Object,
    Mesh,
    Attribute,
)
from enum import Enum
from typing import Optional
import numpy as np
from szio.gta5 import ShaderManager
from ..sollumz_properties import SollumType


class ClothAttr(str, Enum):
    PINNED = ".cloth.pinned"
    VERTEX_WEIGHT = ".cloth.weight"
    INFLATION_SCALE = ".cloth.inflation_scale"
    FORCE_TRANSFORM = ".cloth.force_transform"
    PIN_RADIUS = ".cloth.pin_radius"
    EDGE_COMPRESSION = ".cloth.edge_compression"

    @property
    def type(self):
        match self:
            # pinned should be "BOOLEAN" but boolean attributes are not accessible through bmesh API
            case (
                ClothAttr.PINNED |
                ClothAttr.FORCE_TRANSFORM
            ):
                return "INT"
            case (
                ClothAttr.VERTEX_WEIGHT |
                ClothAttr.INFLATION_SCALE |
                ClothAttr.EDGE_COMPRESSION
            ):
                return "FLOAT"
            case ClothAttr.PIN_RADIUS:
                # really just 4 independent floats, representing up to 4 pin radius sets, not a color
                return "FLOAT_COLOR"
            case _:
                assert False, f"Type not set for cloth attribute '{self}'"

    @property
    def domain(self):
        match self:
            case (
                ClothAttr.PINNED |
                ClothAttr.PIN_RADIUS |
                ClothAttr.VERTEX_WEIGHT |
                ClothAttr.INFLATION_SCALE |
                ClothAttr.FORCE_TRANSFORM
            ):
                return "POINT"
            case ClothAttr.EDGE_COMPRESSION:
                return "EDGE"
            case _:
                assert False, f"Domain not set for cloth attribute '{self}'"

    @property
    def default_value(self) -> object:
        match self:
            case (
                ClothAttr.PINNED |
                ClothAttr.FORCE_TRANSFORM
            ):
                return 0
            case ClothAttr.PIN_RADIUS:
                return (0.0, 0.0, 0.0, 0.0)
            case ClothAttr.VERTEX_WEIGHT:
                return 0.002025
            case ClothAttr.INFLATION_SCALE:
                return 0.0
            case ClothAttr.EDGE_COMPRESSION:
                # Same value that was hardcoded before this attribute existed, so meshes without the attribute
                # keep exporting exactly as they did
                return 0.25
            case _:
                assert False, f"Default value not set for cloth attribute '{self}'"

    @property
    def label(self) -> str:
        match self:
            case ClothAttr.PINNED:
                return "Pinned"
            case ClothAttr.PIN_RADIUS:
                return "Pin Radius"
            case ClothAttr.VERTEX_WEIGHT:
                return "Mass Per Vertex"
            case ClothAttr.INFLATION_SCALE:
                return "Inflation Scale"
            case ClothAttr.FORCE_TRANSFORM:
                return "Force Transform"
            case ClothAttr.EDGE_COMPRESSION:
                return "Edge Compression"
            case _:
                assert False, f"Label not set for cloth attribute '{self}'"

    @property
    def description(self) -> str:
        match self:
            case ClothAttr.PINNED:
                return "If set, the vertex will be static"
            case ClothAttr.PIN_RADIUS:
                return "Soft-pinning radius"
            case ClothAttr.VERTEX_WEIGHT:
                return "Determines how heavy each vertex of the cloth mesh is"
            case ClothAttr.INFLATION_SCALE:
                return "Determines the elasticity of each vertex in the cloth mesh"
            case ClothAttr.FORCE_TRANSFORM:
                return (
                    "Apply a transform to the force vector at this vertex. "
                    "0 = no transform, 1 = rotate right, 2 = rotate left"
                )
            case ClothAttr.EDGE_COMPRESSION:
                return (
                    "How much the edge resists being squashed shorter than its rest length. "
                    "0 = folds freely, 1 = rigid"
                )
            case _:
                assert False, f"Description not set for cloth attribute '{self}'"


def mesh_add_cloth_attribute(mesh: Mesh, attr: ClothAttr) -> Attribute:
    mesh_attr = mesh.attributes.get(attr, None)
    return mesh.attributes.new(attr, attr.type, attr.domain) if mesh_attr is None else mesh_attr


def mesh_has_cloth_attribute(mesh: Mesh, attr: ClothAttr) -> bool:
    return attr in mesh.attributes


def mesh_get_cloth_attribute_values(mesh: Mesh, attr: ClothAttr) -> np.ndarray:
    num = 0
    match attr.domain:
        case "EDGE":
            num = len(mesh.edges)
        case "POINT":
            num = len(mesh.vertices)
        case _:
            assert False, f"Domain '{attr.domain}' not handled"

    values = np.array([attr.default_value] * num)
    mesh_attr = mesh.attributes.get(attr, None)
    if mesh_attr is not None:
        if attr.type == "FLOAT_COLOR":
            mesh_attr.data.foreach_get("color", values.ravel())
        else:
            mesh_attr.data.foreach_get("value", values)

    return values


def mesh_get_cloth_edge_compression_map(mesh: Mesh) -> dict[tuple[int, int], float]:
    """Map of ``(lower_vertex_index, higher_vertex_index)`` to its edge compression weight.

    Built once per export so looking up the weight of an edge is O(1). The verlet edges are reordered and padded when
    exported (see ``_cloth_sort_verlet_edges``), so they can only be matched back to mesh edges by vertex pair, never
    by index.
    """
    values = mesh_get_cloth_attribute_values(mesh, ClothAttr.EDGE_COMPRESSION)
    compression_map = {}
    for edge in mesh.edges:
        v0, v1 = edge.vertices
        key = (v0, v1) if v0 < v1 else (v1, v0)
        compression_map[key] = float(values[edge.index])

    return compression_map


def mesh_set_cloth_edge_compression(
    mesh: Mesh,
    cloth_edges: list,
    mesh_vert_to_cloth_vert: Optional[np.ndarray] = None,
):
    """Import the compression weights of ``cloth_edges`` onto the mesh edge compression attribute.

    Must be called only after every edge exists in the mesh, including the loose custom edges, so the attribute is
    allocated with the final edge count.

    ``mesh_vert_to_cloth_vert`` maps mesh vertex indices to cloth vertex indices; pass ``None`` when both use the same
    indices. Degenerate edges (both ends on the same vertex) are the padding added by the exporter and are skipped.
    """
    compression_by_cloth_edge = {}
    for cloth_edge in cloth_edges:
        v0, v1 = cloth_edge.vertex0, cloth_edge.vertex1
        if v0 == v1:
            continue

        key = (v0, v1) if v0 < v1 else (v1, v0)
        compression_by_cloth_edge[key] = cloth_edge.compression_weight

    if not compression_by_cloth_edge:
        return

    mesh_attr = mesh_add_cloth_attribute(mesh, ClothAttr.EDGE_COMPRESSION)
    values = np.full(len(mesh.edges), ClothAttr.EDGE_COMPRESSION.default_value, dtype=np.float32)
    for edge in mesh.edges:
        mv0, mv1 = edge.vertices
        cv0 = mv0 if mesh_vert_to_cloth_vert is None else mesh_vert_to_cloth_vert[mv0]
        cv1 = mv1 if mesh_vert_to_cloth_vert is None else mesh_vert_to_cloth_vert[mv1]
        key = (cv0, cv1) if cv0 < cv1 else (cv1, cv0)
        compression = compression_by_cloth_edge.get(key, None)
        if compression is not None:
            values[edge.index] = compression

    mesh_attr.data.foreach_set("value", values)


def is_cloth_mesh_object(mesh_obj: Optional[Object]) -> bool:
    """Checks whether the mesh object is valid cloth mesh."""
    if (
        mesh_obj is None or
        mesh_obj.sollum_type not in {SollumType.DRAWABLE_MODEL, SollumType.CHARACTER_CLOTH_MESH} or
        mesh_obj.type != "MESH"
    ):
        return False

    if mesh_obj.sollum_type == SollumType.CHARACTER_CLOTH_MESH:
        # Character cloth mesh are not supposed to have any materials, so don't need to check anything else
        return True

    mesh = mesh_obj.data
    return is_cloth_mesh(mesh)


def is_cloth_mesh(mesh: Optional[Mesh]) -> bool:
    """Gets whether the mesh is valid cloth mesh."""
    if mesh is None:
        return False

    num_cloth_materials = 0
    num_other_materials = 0
    for material in mesh.materials:
        shader_def = ShaderManager.find_shader(material.shader_properties.filename)
        is_cloth_material = shader_def is not None and shader_def.is_cloth
        if is_cloth_material:
            num_cloth_materials += 1
            if num_cloth_materials > 1:
                break
        else:
            num_other_materials += 1
            break

    return num_cloth_materials == 1 and num_other_materials == 0
