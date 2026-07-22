#!/usr/bin/env python3
"""
render_cornell.py — 标准 Cornell Box 渲染

经典 Cornell Box 配置:
  - 左墙: 红色, 右墙: 绿色, 后墙/地板/天花板: 白色
  - 两个方块: 高的左侧 + 矮的右侧
  - 天花板中央面光源, 相机从前方开口看入

混合模式: 可选 --quantum 参数启用 Grover 量子搜索或模拟退火
作为协处理器处理部分光线的相交查询。
"""

import numpy as np
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from taichi_renderer import TaichiRenderer, render_kernel  # noqa: F401
from quantum_oracle import HybridIntersectSolver, QISKIT_AVAILABLE


# ══════════════════════════════════════════════════════════════════════
#  场景构建
# ══════════════════════════════════════════════════════════════════════

def build_cornell_box() -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    手动构建标准 Cornell Box (34 三角形)。

    坐标系: [0,1]^3, 前墙 (z=0) 开口朝向 -z。
    每面墙两个三角形, 两个方块各 12 三角形。
    """
    verts = []
    faces = []
    albedos_list = []
    normals_list = []

    RED = np.array([0.75, 0.10, 0.10], dtype=np.float32)
    GREEN = np.array([0.10, 0.55, 0.10], dtype=np.float32)
    WHITE = np.array([0.80, 0.80, 0.80], dtype=np.float32)
    BOX1 = np.array([0.85, 0.82, 0.78], dtype=np.float32)
    BOX2 = np.array([0.82, 0.82, 0.85], dtype=np.float32)

    def add_quad(p0, p1, p2, p3, color):
        """添加四边形 (2 三角形) + 法线 + 颜色。"""
        v0, v1, v2, v3 = map(np.array, (p0, p1, p2, p3))
        e1 = v1 - v0
        e2 = v2 - v0
        n = np.cross(e1, e2)
        n = n / (np.linalg.norm(n) + 1e-8)

        base = len(verts)
        verts.extend([v0, v1, v2, v3])
        faces.extend([[base, base+1, base+2], [base, base+2, base+3]])
        for _ in range(2):
            albedos_list.append(color)
            normals_list.append(n)

    # ── 5 面墙 ──────────────────────────────────────────
    # 地板 (y=0, 法线 +y)
    add_quad([0,0,0], [1,0,0], [1,0,1], [0,0,1], WHITE)
    # 天花板 (y=1, 法线 -y)
    add_quad([0,1,0], [0,1,1], [1,1,1], [1,1,0], WHITE)
    # 后墙 (z=1, 法线 -z, 朝向场景内部)
    add_quad([0,0,1], [0,1,1], [1,1,1], [1,0,1], WHITE)
    # 左墙 (x=0, 法线 +x, 红色)
    add_quad([0,0,0], [0,0,1], [0,1,1], [0,1,0], RED)
    # 右墙 (x=1, 法线 -x, 绿色)
    add_quad([1,0,0], [1,1,0], [1,1,1], [1,0,1], GREEN)

    # ── 高方块 (左侧, 旋转) ─────────────────────────────
    # 中心 (0.35, 0.33, 0.35), 尺寸 0.33x0.66x0.33, 绕 y 轴旋转 ~18°
    cx1, cy1, cz1 = 0.35, 0.33, 0.35
    w1, h1, d1 = 0.33, 0.66, 0.33
    ang1 = np.radians(18)
    c1, s1 = np.cos(ang1), np.sin(ang1)

    def rot_y(p, c, s):
        return np.array([p[0]*c + p[2]*s, p[1], -p[0]*s + p[2]*c])

    def add_box(cx, cy, cz, w, h, d, rot_fn, color):
        """添加 6 面 × 2 三角形 = 12 三角形。"""
        hw, hh, hd = w/2, h/2, d/2
        # 8 个顶点 (局部坐标)
        local = [
            [-hw, -hh, -hd], [ hw, -hh, -hd], [ hw,  hh, -hd], [-hw,  hh, -hd],
            [-hw, -hh,  hd], [ hw, -hh,  hd], [ hw,  hh,  hd], [-hw,  hh,  hd],
        ]
        # 变换到世界坐标
        world = [rot_fn(p, c1, s1) + np.array([cx, cy, cz]) for p in local]

        # 6 个面 (每面 4 个顶点索引)
        box_faces = [
            (0,1,2,3, [ 0, 0,-1]),  # front (-z)
            (5,4,7,6, [ 0, 0, 1]),  # back (+z)
            (4,0,3,7, [-1, 0, 0]),  # left (-x)
            (1,5,6,2, [ 1, 0, 0]),  # right (+x)
            (4,5,1,0, [ 0,-1, 0]),  # bottom (-y)
            (3,2,6,7, [ 0, 1, 0]),  # top (+y)
        ]
        for v0i, v1i, v2i, v3i, n_dir in box_faces:
            v0, v1, v2, v3 = world[v0i], world[v1i], world[v2i], world[v3i]
            # 变换法线
            n = rot_fn(np.array(n_dir, dtype=float), c1, s1)
            n = n / (np.linalg.norm(n) + 1e-8)
            base = len(verts)
            verts.extend([v0, v1, v2, v3])
            faces.extend([[base, base+1, base+2], [base, base+2, base+3]])
            for _ in range(2):
                albedos_list.append(color)
                normals_list.append(n)

    add_box(cx1, cy1, cz1, w1, h1, d1, rot_y, BOX1)

    # ── 矮方块 (右侧, 不旋转) ───────────────────────────
    cx2, cy2, cz2 = 0.70, 0.165, 0.60
    w2, h2, d2 = 0.33, 0.33, 0.33

    def rot_none(p, c, s):
        return p.copy()

    add_box(cx2, cy2, cz2, w2, h2, d2, rot_none, BOX2)

    # ── 转换为 NumPy 数组 ───────────────────────────────
    n_tris = len(faces)
    tris_arr = np.zeros((n_tris, 3, 3), dtype=np.float32)
    for i, f in enumerate(faces):
        for j in range(3):
            tris_arr[i, j] = verts[f[j]]

    norms_arr = np.array(normals_list, dtype=np.float32)
    albedos_arr = np.array(albedos_list, dtype=np.float32)
    rough = 0.6

    return tris_arr, norms_arr, albedos_arr, rough


# ══════════════════════════════════════════════════════════════════════
#  主函数
# ══════════════════════════════════════════════════════════════════════

def main():
    import argparse

    parser = argparse.ArgumentParser(description="Standard Cornell Box Renderer")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--quantum", type=float, default=0.0,
                        help="Fraction of rays via Grover/annealing (0.0-1.0)")
    parser.add_argument("--no-quantum", action="store_true",
                        help="Force annealing backend (skip Qiskit Grover)")
    parser.add_argument("--output", type=str, default="cornell_box.png")
    parser.add_argument("--demo-search", action="store_true",
                        help="Run a single search demo before rendering")
    args = parser.parse_args()

    W, H = args.width, args.height

    print("=" * 55)
    print("  Standard Cornell Box Renderer")
    print("  Hybrid Quantum-Classical v2.0")
    print("=" * 55)

    # ── 构建场景 ────────────────────────────────────────
    print("[1/4] Building Cornell Box scene...")
    tris, norms, albedos, rough = build_cornell_box()
    print(f"       {len(tris)} triangles")
    print(f"       Walls: 5 (red/green/white x3)")
    print(f"       Objects: 2 boxes (tall rotated + short)")

    # ── 混合求解器 ──────────────────────────────────────
    print()
    print("[2/4] Setting up hybrid intersect solver...")
    solver = HybridIntersectSolver(
        tri_vertices=tris,
        tri_aabbs=np.concatenate([
            tris.min(axis=1), tris.max(axis=1)
        ], axis=1).astype(np.float32),
        prefer_quantum=not args.no_quantum,
        max_qubits=12,
    )
    backend_label = "Grover Quantum Search" if solver.backend_name == "grover" \
        else "Simulated Annealing (local CPU)"
    print(f"       Backend: {backend_label}")
    print(f"       Qiskit available: {QISKIT_AVAILABLE}")
    print(f"       Primitives: {solver.n_tris}, Qubits: {solver.n_qubits}, "
          f"States: {solver.n_states}")

    # ── 搜索 demo ───────────────────────────────────────
    if args.demo_search:
        print()
        print("  ── Search Demo ──")
        ro = np.array([0.5, 0.5, -1.2], dtype=np.float32)
        rd = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        t0 = time.time()
        pid, t_hit = solver.query_nearest(ro, rd, tris, 0.001, 100.0)
        t1 = time.time()
        if pid >= 0:
            print(f"  ✓ Hit: primitive #{pid}, t={t_hit:.4f}")
        else:
            print(f"  ✗ No hit (miss)")
        print(f"  Query time: {t1-t0:.4f}s")
        print()

    # ── 渲染 ────────────────────────────────────────────
    print("[3/4] Rendering...")
    quantum_ratio = args.quantum
    if quantum_ratio > 0:
        print(f"       Hybrid mode: {quantum_ratio*100:.1f}% rays via {solver.backend_name}")
    else:
        print("       Classical-only mode")

    renderer = TaichiRenderer(
        width=W, height=H,
        tris=tris, norms=norms, albedos=albedos, roughness=rough,
        quantum_solver=solver if quantum_ratio > 0 else None,
        quantum_ratio=quantum_ratio,
    )
    renderer.set_camera(
        pos=[0.5, 0.5, -1.2],
        target=[0.5, 0.5, 0.5],
        up=[0, 1, 0],
        fov_deg=50,
    )
    renderer.set_light(
        pos=[0.5, 0.999, 0.5],
        color=(18.0, 16.0, 14.0),
        radius=0.12,
    )

    t0 = time.time()
    image = renderer.render()
    t1 = time.time()
    print(f"       Render time: {t1-t0:.2f}s")

    # ── 保存 ────────────────────────────────────────────
    print()
    print("[4/4] Saving image...")
    import imageio
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output)
    img_out = (image * 255).clip(0, 255).astype(np.uint8)
    imageio.imwrite(out_path, img_out)
    print(f"       Saved to {out_path}")

    print()
    print(f"  Image range: [{image.min():.4f}, {image.max():.4f}]")
    print(f"  Mean: {image.mean():.4f}")
    print("=" * 55)


if __name__ == "__main__":
    main()
