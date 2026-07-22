#!/usr/bin/env python3
"""
main.py — 混合量子-经典光线追踪渲染器 (Paralith-Q v2.0)

入口: 支持 .obj/.ply 网格加载 或 程序化 Cornell Box 场景。
经典侧 Taichi 并行渲染, 量子/退火侧通过 HybridIntersectSolver 处理交点查询。

═══════════════════════════════════════════════════════════════════
  Architecture
═══════════════════════════════════════════════════════════════════

  ┌──────────────┐      ┌──────────────────┐      ┌──────────────┐
  │  Mesh Loader │─────▶│  Taichi Renderer │─────▶│  PNG Output  │
  │  (trimesh)   │      │  (GPU kernel)    │      │              │
  └──────────────┘      └────────┬─────────┘      └──────────────┘
                                 │ quantum_ratio > 0
                         ┌───────▼────────────────┐
                         │  HybridIntersectSolver │
                         │  ├─ Grover (Qiskit)    │
                         │  └─ Annealing (CPU)    │
                         └────────────────────────┘

References:
  [1] QRF — arXiv:2211.03418
  [2] Towards Quantum Ray Tracing — IEEE TVCG 2025
  [3] A Framework for Quantum Ray Tracing — arXiv:2203.15451
  [4] Quantum Ray Tracing — CNMAC 2025
  [5] Kirkpatrick et al. 1983 — Simulated Annealing
"""

import argparse
import os
import sys
import time
import traceback

import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)


# ──────────────────────────────────────────────────────────────────────
#  Scene setup
# ──────────────────────────────────────────────────────────────────────

def setup_procedural_scene():
    """程序化 Cornell Box 场景。"""
    from render_cornell import build_cornell_box
    tris, norms, albedos, rough = build_cornell_box()
    print(f"[Scene] Procedural Cornell Box: {len(tris)} triangles")
    return tris, norms, albedos, rough


def load_mesh_scene(mesh_path: str):
    """加载 .obj/.ply 网格。"""
    import trimesh
    mesh = trimesh.load(mesh_path)
    if hasattr(mesh, 'geometry'):
        mesh = trimesh.util.concatenate(list(mesh.geometry.values()))

    tris = np.array(mesh.triangles, dtype=np.float32)
    norms = np.array(mesh.triangle_normals, dtype=np.float32)

    # 统一 albedo (从材质提取或默认灰)
    albedos = np.full((len(tris), 3), 0.8, dtype=np.float32)
    rough = 0.5

    # 归一化到 [0,1] 包围盒
    bbox_min = tris.min(axis=(0, 1))
    bbox_max = tris.max(axis=(0, 1))
    scale = (bbox_max - bbox_min).max()
    if scale > 0:
        tris = (tris - bbox_min) / scale
    print(f"[Scene] Loaded mesh: {len(tris)} triangles from {mesh_path}")
    return tris, norms, albedos, rough


# ──────────────────────────────────────────────────────────────────────
#  Main
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Hybrid Quantum-Classical Ray Tracing Renderer (Paralith-Q v2.0)"
    )
    parser.add_argument("--mesh", type=str, default=None,
                        help="Path to .obj/.ply mesh (default: procedural Cornell box)")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--quantum", type=float, default=0.0,
                        help="Fraction of rays via Grover/annealing (0.0-1.0)")
    parser.add_argument("--output", type=str, default="output.png")
    parser.add_argument("--demo-search", action="store_true",
                        help="Run a single search demo before rendering")
    args = parser.parse_args()

    print("=" * 60)
    print("  Paralith-Q v2.0 — Hybrid Quantum-Classical Ray Tracer")
    print("=" * 60)

    # ── Step 1: 场景 ────────────────────────────────────
    print("\n[1/4] Loading scene...")
    if args.mesh:
        tris, norms, albedos, rough = load_mesh_scene(args.mesh)
    else:
        tris, norms, albedos, rough = setup_procedural_scene()

    # ── Step 2: 混合求解器 ──────────────────────────────
    print("\n[2/4] Setting up hybrid intersect solver...")
    from quantum_oracle import HybridIntersectSolver, QISKIT_AVAILABLE

    tri_aabbs = np.concatenate([
        tris.min(axis=1), tris.max(axis=1)
    ], axis=1).astype(np.float32)

    solver = HybridIntersectSolver(
        tri_vertices=tris,
        tri_aabbs=tri_aabbs,
        prefer_quantum=True,
        max_qubits=12,
    )

    backend_label = "Grover Quantum Search" if solver.backend_name == "grover" \
        else "Simulated Annealing (local CPU)"
    print(f"       Backend: {backend_label}")
    print(f"       Qiskit available: {QISKIT_AVAILABLE}")
    print(f"       Primitives: {solver.n_tris}, Qubits: {solver.n_qubits}")

    # ── 搜索 demo ───────────────────────────────────────
    if args.demo_search:
        print("\n  ── Search Demo ──")
        ro = np.array([0.5, 0.5, -1.2], dtype=np.float32)
        rd = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        t0 = time.time()
        pid, t_hit = solver.query_nearest(ro, rd, tris, 0.001, 100.0)
        t1 = time.time()
        if pid >= 0:
            print(f"  ✓ Hit: primitive #{pid}, t={t_hit:.4f}")
        else:
            print(f"  ✗ No hit (miss)")
        print(f"  Query time: {t1-t0:.4f}s\n")

    # ── Step 3: 渲染 ────────────────────────────────────
    print("[3/4] Rendering...")
    from taichi_renderer import TaichiRenderer

    quantum_ratio = args.quantum
    if quantum_ratio > 0:
        print(f"       Hybrid: {quantum_ratio*100:.1f}% rays via {solver.backend_name}")
    else:
        print("       Classical-only mode")

    renderer = TaichiRenderer(
        width=args.width, height=args.height,
        tris=tris, norms=norms, albedos=albedos, roughness=rough,
        quantum_solver=solver if quantum_ratio > 0 else None,
        quantum_ratio=quantum_ratio,
    )
    renderer.set_camera(pos=[0.5, 0.5, -1.2], target=[0.5, 0.5, 0.5],
                        up=[0, 1, 0], fov_deg=50)
    renderer.set_light(pos=[0.5, 0.999, 0.5], color=(18, 16, 14), radius=0.12)

    t0 = time.time()
    try:
        image = renderer.render()
    except Exception as e:
        print(f"[ERROR] Render failed: {e}")
        traceback.print_exc()
        sys.exit(1)
    t1 = time.time()
    print(f"       Render time: {t1-t0:.2f}s")

    # ── Step 4: 保存 ────────────────────────────────────
    print("\n[4/4] Saving output...")
    import imageio
    out_path = os.path.join(SCRIPT_DIR, args.output)
    img_out = (image * 255).clip(0, 255).astype(np.uint8)
    imageio.imwrite(out_path, img_out)
    print(f"       Saved to {out_path}")

    print(f"\n  Resolution: {args.width}x{args.height}")
    print(f"  Quantum ratio: {quantum_ratio*100:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
