"""Benchmark geometries, mesh readers and statistics."""

from .cad import CAD_EXTS, IGES_EXTS, STEP_EXTS, import_cad, mesh_threads, remesh_cad, repair_mesh
from .estimate import edge_length_for, estimate
from .mesh_io import load_mesh, write_msh, write_obj, write_stl
from .shapes import SHAPES, build_surface_mesh, generate
from .topology import (
    check_orientation,
    mesh_stats,
    orient_consistent,
    orient_outward,
    signed_volume,
    triangle_areas,
    triangle_normals,
)

__all__ = [
    "CAD_EXTS",
    "IGES_EXTS",
    "STEP_EXTS",
    "SHAPES",
    "build_surface_mesh",
    "check_orientation",
    "edge_length_for",
    "estimate",
    "generate",
    "import_cad",
    "load_mesh",
    "mesh_stats",
    "mesh_threads",
    "orient_consistent",
    "orient_outward",
    "remesh_cad",
    "repair_mesh",
    "signed_volume",
    "triangle_areas",
    "triangle_normals",
    "write_msh",
    "write_obj",
    "write_stl",
]
