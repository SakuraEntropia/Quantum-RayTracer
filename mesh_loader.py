"""
mesh_loader.py — Mesh Loading & BVH Construction

Loads .obj/.ply triangle meshes via `trimesh`, extracts vertex/index data,
and builds a simple BVH (Bounding Volume Hierarchy) for spatial acceleration.

The BVH is built on the host (NumPy) and then uploaded to Taichi fields
for GPU-side intersection testing.

Dependencies: trimesh, numpy
"""

from __future__ import annotations

import numpy as np
import trimesh

from dataclasses import dataclass, field
from typing import Optional


# ──────────────────────────────────────────────────────────────────────
# Data Structures
# ──────────────────────────────────────────────────────────────────────

@dataclass
class Triangle:
    """Single triangle primitive."""
    v0: np.ndarray   # shape (3,)
    v1: np.ndarray
    v2: np.ndarray
    normal: np.ndarray
    centroid: np.ndarray
    prim_id: int


@dataclass
class BVHNode:
    """BVH node — axis-aligned bounding box + children/primitives."""
    bbox_min: np.ndarray
    bbox_max: np.ndarray
    left: Optional["BVHNode"] = None
    right: Optional["BVHNode"] = None
    prim_ids: list = field(default_factory=list)  # leaf-only
    is_leaf: bool = False


@dataclass
class SceneData:
    """Flat arrays ready for Taichi upload."""
    vertices: np.ndarray      # (N_tri*3, 3) — flattened triangle verts
    normals: np.ndarray       # (N_tri*3, 3)
    tri_count: int
    bvh_nodes: np.ndarray     # (M, ...) flat BVH
    bvh_count: int


# ──────────────────────────────────────────────────────────────────────
# Mesh Loading
# ──────────────────────────────────────────────────────────────────────

class MeshLoader:
    """
    Loads triangle meshes from disk and prepares flat arrays
    for both Taichi (GPU) and Qiskit (quantum oracle) backends.
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.mesh: Optional[trimesh.Trimesh] = None
        self.triangles: list[Triangle] = []
        self._load()

    def _load(self) -> None:
        """Load mesh via trimesh; supports .obj, .ply, .stl, etc."""
        try:
            self.mesh = trimesh.load(self.filepath, force="mesh")
        except Exception as e:
            raise FileNotFoundError(
                f"Failed to load mesh '{self.filepath}': {e}"
            )

        if not isinstance(self.mesh, trimesh.Trimesh):
            raise TypeError(f"Expected Trimesh, got {type(self.mesh)}")

        if len(self.mesh.faces) == 0:
            raise ValueError("Mesh has zero faces")

        # Ensure normals are computed
        if self.mesh.face_normals is None or len(self.mesh.face_normals) == 0:
            self.mesh.merge_vertices()
            self.mesh.fix_normals()

        verts = self.mesh.vertices  # (V, 3)
        faces = self.mesh.faces     # (F, 3)
        norms = self.mesh.face_normals  # (F, 3)

        self.triangles = []
        for i, (f, n) in enumerate(zip(faces, norms)):
            v0 = verts[f[0]].astype(np.float32)
            v1 = verts[f[1]].astype(np.float32)
            v2 = verts[f[2]].astype(np.float32)
            centroid = (v0 + v1 + v2) / 3.0
            self.triangles.append(
                Triangle(v0=v0, v1=v1, v2=v2,
                         normal=n.astype(np.float32),
                         centroid=centroid.astype(np.float32),
                         prim_id=i)
            )

    # ── Flat array extraction ────────────────────────────────

    def get_flat_arrays(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (triangles_flat, normals_flat) where:
          triangles_flat: (N, 3, 3) — [tri_idx][vertex_idx][xyz]
          normals_flat:   (N, 3)
        """
        N = len(self.triangles)
        tris = np.zeros((N, 3, 3), dtype=np.float32)
        norms = np.zeros((N, 3), dtype=np.float32)
        for i, t in enumerate(self.triangles):
            tris[i, 0] = t.v0
            tris[i, 1] = t.v1
            tris[i, 2] = t.v2
            norms[i] = t.normal
        return tris, norms

    # ── Procedural fallback mesh ─────────────────────────────

    @staticmethod
    def create_cornell_box() -> "MeshLoader":
        """
        Generate a simple Cornell-box-like scene procedurally
        (no external file needed). Returns a MeshLoader with
        a constructed trimesh.
        """
        # Cornell box dimensions
        s = 1.0
        # 5 walls + 2 boxes, all as triangles
        verts = []
        faces = []

        def add_quad(p0, p1, p2, p3):
            """Add a quad as two triangles."""
            base = len(verts)
            verts.extend([p0, p1, p2, p3])
            faces.extend([[base, base+1, base+2], [base, base+2, base+3]])

        # Floor
        add_quad([0,0,0], [s,0,0], [s,0,s], [0,0,s])
        # Ceiling
        add_quad([0,s,0], [0,s,s], [s,s,s], [s,s,0])
        # Back wall
        add_quad([0,0,s], [s,0,s], [s,s,s], [0,s,s])
        # Left wall (red)
        add_quad([0,0,0], [0,0,s], [0,s,s], [0,s,0])
        # Right wall (green)
        add_quad([s,0,0], [s,s,0], [s,s,s], [s,0,s])

        # Central sphere approximation (icosphere)
        sphere = trimesh.creation.icosphere(subdivisions=2, radius=0.25)
        sphere.apply_translation([0.5, 0.25, 0.5])
        base = len(verts)
        verts.extend(sphere.vertices.tolist())
        faces.extend([[f[0]+base, f[1]+base, f[2]+base] for f in sphere.faces])

        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        mesh.fix_normals()

        # Create a temporary loader without file I/O
        loader = MeshLoader.__new__(MeshLoader)
        loader.filepath = "<procedural:cornell_box>"
        loader.mesh = mesh
        loader.triangles = []

        verts = mesh.vertices
        faces = mesh.faces
        norms = mesh.face_normals
        for i, (f, n) in enumerate(zip(faces, norms)):
            loader.triangles.append(
                Triangle(
                    v0=verts[f[0]].astype(np.float32),
                    v1=verts[f[1]].astype(np.float32),
                    v2=verts[f[2]].astype(np.float32),
                    normal=n.astype(np.float32),
                    centroid=((verts[f[0]]+verts[f[1]]+verts[f[2]])/3).astype(np.float32),
                    prim_id=i,
                )
            )
        return loader


# ──────────────────────────────────────────────────────────────────────
# BVH Builder (simple median-split, host-side)
# ──────────────────────────────────────────────────────────────────────

class BVHBuilder:
    """
    Builds a simple BVH using median-split on the longest axis.
    The resulting tree is flattened into arrays for Taichi upload.

    This is intentionally simple — for production, consider SBVH or
    HLBVH. The focus of this project is the quantum-classical hybrid,
    not BVH optimality.
    """

    MAX_LEAF_PRIMS = 4

    def __init__(self, triangles: list[Triangle]):
        self.tris = triangles
        self.nodes: list[BVHNode] = []
        self.flat_nodes: list[dict] = []

    def build(self) -> "BVHBuilder":
        """Build BVH and flatten to linear array."""
        if not self.tris:
            raise ValueError("Cannot build BVH from empty triangle list")
        all_ids = list(range(len(self.tris)))
        self._build_recursive(all_ids, depth=0)
        self._flatten()
        return self

    def _bbox_of(self, prim_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        """Compute AABB of a set of primitives."""
        all_v = []
        for pid in prim_ids:
            t = self.tris[pid]
            all_v.extend([t.v0, t.v1, t.v2])
        arr = np.array(all_v, dtype=np.float32)
        return arr.min(axis=0), arr.max(axis=0)

    def _build_recursive(self, prim_ids: list[int], depth: int) -> int:
        """Returns node index in self.nodes."""
        bmin, bmax = self._bbox_of(prim_ids)
        node = BVHNode(bbox_min=bmin, bbox_max=bmax)

        # Leaf?
        if len(prim_ids) <= self.MAX_LEAF_PRIMS or depth > 20:
            node.is_leaf = True
            node.prim_ids = prim_ids
            self.nodes.append(node)
            return len(self.nodes) - 1

        # Split on longest axis
        extent = bmax - bmin
        axis = int(np.argmax(extent))

        # Sort by centroid on chosen axis
        sorted_ids = sorted(
            prim_ids,
            key=lambda i: self.tris[i].centroid[axis]
        )
        mid = len(sorted_ids) // 2
        left_ids = sorted_ids[:mid]
        right_ids = sorted_ids[mid:]

        if not left_ids:
            # Fallback: all go right
            node.is_leaf = True
            node.prim_ids = prim_ids
            self.nodes.append(node)
            return len(self.nodes) - 1

        self.nodes.append(node)  # placeholder; will update children
        node_idx = len(self.nodes) - 1

        left_idx = self._build_recursive(left_ids, depth + 1)
        right_idx = self._build_recursive(right_ids, depth + 1)

        self.nodes[node_idx].left = self.nodes[left_idx]
        self.nodes[node_idx].right = self.nodes[right_idx]
        return node_idx

    # ── Flatten BVH for GPU upload ───────────────────────────
    #
    # Flat node layout (8 floats + 4 ints = 48 bytes per node):
    #   [bmin.x, bmin.y, bmin.z, bmax.x, bmax.y, bmax.z,
    #    left_child, right_child, prim_start, prim_count]
    # If prim_count > 0 → leaf; left/right = -1
    # If prim_count == 0 → internal; prim_start = -1

    def _flatten(self) -> None:
        """Flatten BVH into a linear array."""
        self.flat_nodes = []
        self.prim_ids_flat = []

        node_map = {}  # BVHNode → flat index

        # First pass: assign indices
        for i, node in enumerate(self.nodes):
            node_map[id(node)] = i

        # Second pass: build flat array
        for node in self.nodes:
            left_idx = node_map.get(id(node.left), -1) if node.left else -1
            right_idx = node_map.get(id(node.right), -1) if node.right else -1

            if node.is_leaf:
                prim_start = len(self.prim_ids_flat)
                self.prim_ids_flat.extend(node.prim_ids)
                prim_count = len(node.prim_ids)
                left_idx = -1
                right_idx = -1
            else:
                prim_start = -1
                prim_count = 0

            self.flat_nodes.append({
                "bmin": node.bbox_min,
                "bmax": node.bbox_max,
                "left": left_idx,
                "right": right_idx,
                "prim_start": prim_start,
                "prim_count": prim_count,
            })

    def get_flat_bvh(self) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns (flat_nodes, prim_ids) as NumPy arrays.
          flat_nodes: (M, 10) float32 — [bmin(3), bmax(3), left, right, prim_start, prim_count]
          prim_ids:   (P,) int32
        """
        if not self.flat_nodes:
            raise RuntimeError("BVH not built; call build() first")
        N = len(self.flat_nodes)
        arr = np.zeros((N, 10), dtype=np.float32)
        for i, n in enumerate(self.flat_nodes):
            arr[i, 0:3] = n["bmin"]
            arr[i, 3:6] = n["bmax"]
            arr[i, 6] = n["left"]
            arr[i, 7] = n["right"]
            arr[i, 8] = n["prim_start"]
            arr[i, 9] = n["prim_count"]
        prim_ids = np.array(self.prim_ids_flat, dtype=np.int32)
        return arr, prim_ids
