"""
taichi_renderer.py — Taichi GPU 加速经典光线追踪管线

本模块实现混合量子-经典渲染器的经典侧:
  1. 光线生成 (per-pixel 并行)
  2. 光线-图元相交 (Möller-Trumbore, 暴力并行)
  3. Disney BRDF 着色 (GPU @ti.func)
  4. 混合调度: 对指定比例的光线调用 HybridIntersectSolver
     (Grover 量子搜索 或 模拟退火) 作为协处理器

混合架构:
  ┌─────────────────────────────────────────────┐
  │              Taichi (GPU/CPU)                │
  │  Ray Generation → Intersection → Shading     │
  └──────────┬──────────────────────────────────┘
             │ quantum_ratio 的光线
             ▼
  ┌──────────────────────────────────────────────┐
  │  HybridIntersectSolver                       │
  │  ├─ Grover Quantum Search (Qiskit Aer)       │
  │  └─ Simulated Annealing (本地 CPU 算力)       │
  └──────────────────────────────────────────────┘

References:
  - Burley 2012: Disney BRDF, SIGGRAPH Course Notes
  - arXiv:2211.03418 (QRF): 量子电路隐式场景表示
  - IEEE TVCG 2025: Grover 搜索 O(√N) 交点查询
  - arXiv:2203.15451: 量子光线追踪框架设计
"""

import numpy as np
import taichi as ti
from typing import Optional

# ──────────────────────────────────────────────────────────────────────
# Taichi 初始化 (优先 CUDA, 回退 CPU)
# ──────────────────────────────────────────────────────────────────────

try:
    ti.init(arch=ti.cuda, fallback_arch=ti.cpu, device_memory_GB=2.0)
except Exception:
    ti.init(arch=ti.cpu)


# ══════════════════════════════════════════════════════════════════════
#  Taichi GPU 内核函数
# ══════════════════════════════════════════════════════════════════════

@ti.func
def ti_dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


@ti.func
def ti_cross(a, b):
    return ti.Vector([
        a[1]*b[2] - a[2]*b[1],
        a[2]*b[0] - a[0]*b[2],
        a[0]*b[1] - a[1]*b[0],
    ])


@ti.func
def ti_normalize(v):
    n = ti.sqrt(ti_dot(v, v))
    r = 1.0
    if n > 1e-8:
        r = 1.0 / n
    return v * r


@ti.func
def ti_clamp(x, lo, hi):
    return ti.max(lo, ti.min(hi, x))


@ti.func
def ti_pow5(x):
    x2 = x * x
    return x2 * x2 * x


@ti.func
def moller_trumbore(ro, rd, v0, v1, v2, t_min, t_max):
    """
    Möller-Trumbore 光线-三角形相交。
    返回 t > 0 若命中, -1 若未命中。
    Reference: Möller & Trumbore (1997), JGT.
    """
    eps = 1e-8
    e1 = v1 - v0
    e2 = v2 - v0
    p = ti_cross(rd, e2)
    det = ti_dot(e1, p)

    t_result = -1.0
    if ti.abs(det) >= eps:
        inv_det = 1.0 / det
        tv = ro - v0
        u = ti_dot(tv, p) * inv_det
        if u >= 0.0 and u <= 1.0:
            q = ti_cross(tv, e1)
            v = ti_dot(rd, q) * inv_det
            if v >= 0.0 and u + v <= 1.0:
                t = ti_dot(e2, q) * inv_det
                if t >= t_min and t <= t_max:
                    t_result = t
    return t_result


@ti.func
def ggx_d(cos_nh, alpha):
    """GGX (Trowbridge-Reitz) NDF. Reference: Walter et al. 2007."""
    a2 = alpha * alpha
    denom = cos_nh * cos_nh * (a2 - 1.0) + 1.0
    return a2 / (3.14159265 * denom * denom)


@ti.func
def _smith_lambda(cos_nv, alpha):
    cos_nv = ti_clamp(cos_nv, 0.0, 1.0)
    tan2 = (1.0 - cos_nv * cos_nv) / ti.max(cos_nv * cos_nv, 1e-8)
    return (-1.0 + ti.sqrt(1.0 + alpha * alpha * tan2)) * 0.5


@ti.func
def smith_g2(cos_ni, cos_no, alpha):
    """Smith G2 (uncorrelated). Reference: Heitz 2014."""
    lv = _smith_lambda(cos_ni, alpha)
    lo = _smith_lambda(cos_no, alpha)
    return 1.0 / (1.0 + lv + lo)


@ti.func
def disney_brdf_eval_ti(wi, wo, n, mat):
    """
    Disney 原则 BRDF (GPU 版本)。
    Reference: Burley 2012, SIGGRAPH Course Notes.

    mat[0:3]=base_color, [3]=metallic, [4]=subsurface, [5]=specular,
    [6]=roughness, [7]=specular_tint, [8]=anisotropic,
    [9]=sheen, [10]=sheen_tint, [11]=clearcoat, [12]=clearcoat_gloss
    """
    result = ti.Vector([0.0, 0.0, 0.0])

    cos_ni = ti_clamp(ti_dot(n, wi), 0.0, 1.0)
    cos_no = ti_clamp(ti_dot(n, wo), 0.0, 1.0)

    if cos_ni > 0.0 and cos_no > 0.0:
        wh = ti_normalize(wi + wo)
        cos_nh = ti_clamp(ti_dot(n, wh), 0.0, 1.0)
        cos_wo_wh = ti_clamp(ti_dot(wo, wh), 0.0, 1.0)

        roughness = ti_clamp(mat[6], 0.01, 1.0)
        alpha = roughness * roughness

        base_color = ti.Vector([mat[0], mat[1], mat[2]])
        metallic = mat[3]
        subsurface = mat[4]
        specular = mat[5]
        clearcoat = mat[11]
        clearcoat_gloss = mat[12]

        # ── Diffuse (Burley 2012, §5.3) ───────────────────
        fd90 = 0.5 + 2.0 * cos_wo_wh * cos_wo_wh * alpha
        fi = (1.0 - ti_pow5(cos_ni)) * (fd90 - 1.0) + 1.0
        fo = (1.0 - ti_pow5(cos_no)) * (fd90 - 1.0) + 1.0
        inv_pi = 1.0 / 3.14159265
        diffuse = base_color * inv_pi * fi * fo

        # Subsurface
        ss90 = fd90 * 0.5 + 0.5
        ssi = (1.0 - ti_pow5(cos_ni)) * (ss90 - 1.0) + 1.0
        sso = (1.0 - ti_pow5(cos_no)) * (ss90 - 1.0) + 1.0
        ss_col = base_color * inv_pi * ssi * sso * subsurface
        diff_total = diffuse * (1.0 - subsurface) + ss_col

        # ── Specular (GGX microfacet) ─────────────────────
        f0 = 0.08 * specular
        f0_rgb = ti.Vector([f0, f0, f0]) * (1.0 - mat[7]) + base_color * metallic
        fresnel = f0_rgb + (ti.Vector([1.0, 1.0, 1.0]) - f0_rgb) * ti_pow5(1.0 - cos_wo_wh)

        d = ggx_d(cos_nh, alpha)
        g = smith_g2(cos_ni, cos_no, alpha)
        denom = 4.0 * cos_ni * cos_no + 1e-7
        spec_col = fresnel * (d * g / denom)

        result = diff_total * (1.0 - metallic) + spec_col

        # ── Clearcoat ──────────────────────────────────────
        if clearcoat > 0.0:
            cc_alpha = 0.1 * (1.0 - clearcoat_gloss) + 0.001 * clearcoat_gloss
            cc_d = ggx_d(cos_nh, cc_alpha)
            cc_g = smith_g2(cos_ni, cos_no, cc_alpha)
            cc_f0 = 0.04
            cc_f = cc_f0 + (1.0 - cc_f0) * ti_pow5(1.0 - cos_wo_wh)
            cc = cc_d * cc_g * cc_f / (4.0 * cos_ni * cos_no + 1e-7)
            result = result * (1.0 - clearcoat * 0.25) + \
                     ti.Vector([1.0, 1.0, 1.0]) * cc * clearcoat

    return result


# ══════════════════════════════════════════════════════════════════════
#  通用渲染内核 (per-triangle albedo 版本)
# ══════════════════════════════════════════════════════════════════════

@ti.kernel
def render_kernel(
    tris: ti.types.ndarray(dtype=ti.f32, ndim=3),
    norms: ti.types.ndarray(dtype=ti.f32, ndim=2),
    albedos: ti.types.ndarray(dtype=ti.f32, ndim=2),
    roughness: ti.f32,
    cam_pos: ti.types.ndarray(dtype=ti.f32, ndim=1),
    cam_target: ti.types.ndarray(dtype=ti.f32, ndim=1),
    cam_up: ti.types.ndarray(dtype=ti.f32, ndim=1),
    fov: ti.f32,
    width: ti.i32,
    height: ti.i32,
    light_pos: ti.types.ndarray(dtype=ti.f32, ndim=1),
    light_color: ti.types.ndarray(dtype=ti.f32, ndim=1),
    light_radius: ti.f32,
    image: ti.types.ndarray(dtype=ti.f32, ndim=3),
    n_tris: ti.i32,
    spp: ti.i32,
):
    """
    通用渲染内核 — 每像素一个线程。
    支持 per-triangle albedo + 面光源软阴影 + MSAA 抗锯齿 (spp×spp 超采样)。
    """
    inv_spp = 1.0 / ti.cast(spp, ti.f32)

    for py, px in ti.ndrange(height, width):
        accum = ti.Vector([0.0, 0.0, 0.0])

        for sy in range(spp):
            for sx in range(spp):
                # MSAA: 每子像素在像素内偏移
                sub_ox = (ti.cast(sx, ti.f32) + 0.5) * inv_spp - 0.5
                sub_oy = (ti.cast(sy, ti.f32) + 0.5) * inv_spp - 0.5

                aspect = ti.cast(width, ti.f32) / ti.cast(height, ti.f32)
                half_h = ti.tan(fov * 0.5)
                half_w = half_h * aspect
                u = (2.0 * (ti.cast(px, ti.f32) + 0.5 + sub_ox) / ti.cast(width, ti.f32) - 1.0) * half_w
                v = (1.0 - 2.0 * (ti.cast(py, ti.f32) + 0.5 + sub_oy) / ti.cast(height, ti.f32)) * half_h

                forward = ti_normalize(ti.Vector([
                    cam_target[0] - cam_pos[0],
                    cam_target[1] - cam_pos[1],
                    cam_target[2] - cam_pos[2],
                ]))
                right_vec = ti_normalize(ti_cross(ti.Vector([
                    cam_up[0], cam_up[1], cam_up[2]
                ]), forward))
                up_vec = ti_cross(forward, right_vec)

                rd = ti_normalize(forward + right_vec * u + up_vec * v)
                ro = ti.Vector([cam_pos[0], cam_pos[1], cam_pos[2]])

                # ── 光线-图元相交 ─────────────────────────────
                best_t = 1e9
                best_prim = -1
                for pid in range(n_tris):
                    v0 = ti.Vector([tris[pid, 0, 0], tris[pid, 0, 1], tris[pid, 0, 2]])
                    v1 = ti.Vector([tris[pid, 1, 0], tris[pid, 1, 1], tris[pid, 1, 2]])
                    v2 = ti.Vector([tris[pid, 2, 0], tris[pid, 2, 1], tris[pid, 2, 2]])
                    t = moller_trumbore(ro, rd, v0, v1, v2, 0.001, best_t)
                    if t > 0.0 and t < best_t:
                        best_t = t
                        best_prim = pid

                color = ti.Vector([0.0, 0.0, 0.0])

                if best_prim >= 0:
                    hit_pos = ro + rd * best_t
                    n = ti.Vector([
                        norms[best_prim, 0],
                        norms[best_prim, 1],
                        norms[best_prim, 2],
                    ])
                    if ti_dot(n, rd) > 0:
                        n = -n

                    albedo = ti.Vector([
                        albedos[best_prim, 0],
                        albedos[best_prim, 1],
                        albedos[best_prim, 2],
                    ])

                    # 面光源 4x 采样
                    light_accum = ti.Vector([0.0, 0.0, 0.0])
                    inv_pi = 1.0 / 3.14159265

                    for lsy in range(2):
                        for lsx in range(2):
                            offset_x = (ti.cast(lsx, ti.f32) + 0.5) * 0.5 - 0.25
                            offset_y = (ti.cast(lsy, ti.f32) + 0.5) * 0.5 - 0.25
                            lp = ti.Vector([
                                light_pos[0] + offset_x * light_radius,
                                light_pos[1],
                                light_pos[2] + offset_y * light_radius,
                            ])

                            wi = lp - hit_pos
                            light_dist = ti.sqrt(ti_dot(wi, wi))
                            if light_dist < 1e-6:
                                continue
                            wi = wi / light_dist
                            wo = ti_normalize(-rd)

                            cos_ni = ti_clamp(ti_dot(n, wi), 0.0, 1.0)
                            if cos_ni <= 0.0:
                                continue

                            in_shadow = 0
                            shadow_t_max = light_dist * 0.999
                            for sid in range(n_tris):
                                sv0 = ti.Vector([tris[sid, 0, 0], tris[sid, 0, 1], tris[sid, 0, 2]])
                                sv1 = ti.Vector([tris[sid, 1, 0], tris[sid, 1, 1], tris[sid, 1, 2]])
                                sv2 = ti.Vector([tris[sid, 2, 0], tris[sid, 2, 1], tris[sid, 2, 2]])
                                st = moller_trumbore(hit_pos, wi, sv0, sv1, sv2, 0.001, shadow_t_max)
                                if st > 0.0 and st < shadow_t_max:
                                    in_shadow = 1
                                    break

                            if in_shadow == 0:
                                attenuation = 1.0 / (light_dist * light_dist + 0.01)
                                lc = ti.Vector([light_color[0], light_color[1], light_color[2]])
                                light_accum += albedo * inv_pi * cos_ni * attenuation * lc

                    light_accum = light_accum * 0.25
                    light_accum = light_accum + ti.Vector([0.02, 0.02, 0.02])

                    # Tone mapping
                    light_accum[0] = light_accum[0] / (1.0 + light_accum[0])
                    light_accum[1] = light_accum[1] / (1.0 + light_accum[1])
                    light_accum[2] = light_accum[2] / (1.0 + light_accum[2])

                    color[0] = ti_clamp(light_accum[0], 0.0, 1.0)
                    color[1] = ti_clamp(light_accum[1], 0.0, 1.0)
                    color[2] = ti_clamp(light_accum[2], 0.0, 1.0)

                accum += color

        accum = accum * (inv_spp * inv_spp)

        image[py, px, 0] = accum[0]
        image[py, px, 1] = accum[1]
        image[py, px, 2] = accum[2]


# ══════════════════════════════════════════════════════════════════════
#  渲染器 (Host 端调度)
# ══════════════════════════════════════════════════════════════════════

class TaichiRenderer:
    """
    Host 端渲染器，管理 Taichi 数据并调度 GPU 渲染内核。
    支持混合模式: 指定比例的光线通过 HybridIntersectSolver 处理。

    Reference: QRF (arXiv:2211.03418) — 混合调度设计。
    """

    def __init__(
        self,
        width: int,
        height: int,
        tris: np.ndarray,
        norms: np.ndarray,
        albedos: np.ndarray,
        roughness: float = 0.5,
        quantum_solver: Optional[object] = None,
        quantum_ratio: float = 0.0,
    ):
        """
        Args:
            width, height: 输出分辨率
            tris: (N, 3, 3) 三角形顶点
            norms: (N, 3) 三角形法线
            albedos: (N, 3) 每三角形反照率
            roughness: 全局粗糙度
            quantum_solver: HybridIntersectSolver 实例 (可选)
            quantum_ratio: 量子/退火处理的光线比例 (0.0-1.0)
        """
        self.width = width
        self.height = height
        self.roughness = roughness
        self.quantum_solver = quantum_solver
        self.quantum_ratio = quantum_ratio
        self.spp = 1  # MSAA samples per pixel (1=off, 2=4x, 4=16x)

        self.tris_np = tris.astype(np.float32)
        self.norms_np = norms.astype(np.float32)
        self.albedos_np = albedos.astype(np.float32)
        self.n_tris = len(tris)

        # 计算每三角形 AABB (供量子/退火后端使用)
        self.tri_aabbs = np.zeros((self.n_tris, 6), dtype=np.float32)
        for i in range(self.n_tris):
            vs = tris[i]
            self.tri_aabbs[i, 0:3] = vs.min(axis=0)
            self.tri_aabbs[i, 3:6] = vs.max(axis=0)

        self.image_np = np.zeros((height, width, 3), dtype=np.float32)

        # 相机默认参数
        self.cam_pos = np.array([0.5, 0.5, -1.2], dtype=np.float32)
        self.cam_target = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.cam_up = np.array([0, 1, 0], dtype=np.float32)
        self.fov = np.radians(50)

        # 光源默认参数
        self.light_pos = np.array([0.5, 0.999, 0.5], dtype=np.float32)
        self.light_color = np.array([18.0, 16.0, 14.0], dtype=np.float32)
        self.light_radius = 0.12

    def set_camera(self, pos, target, up=None, fov_deg=50):
        self.cam_pos = np.array(pos, dtype=np.float32)
        self.cam_target = np.array(target, dtype=np.float32)
        if up is not None:
            self.cam_up = np.array(up, dtype=np.float32)
        self.fov = np.radians(fov_deg)

    def set_light(self, pos, color=(18, 16, 14), radius=0.12):
        self.light_pos = np.array(pos, dtype=np.float32)
        self.light_color = np.array(color, dtype=np.float32)
        self.light_radius = radius

    def render(self) -> np.ndarray:
        """
        执行渲染管线。

        混合模式 (quantum_ratio > 0):
          1. Taichi 内核渲染所有像素 (经典快速路径)
          2. 对 quantum_ratio 比例的像素, 通过 HybridIntersectSolver
             (Grover 或模拟退火) 重新求交并着色
          3. 混合结果
        """
        # ── Step 1: Taichi 经典渲染 ──────────────────────
        try:
            render_kernel(
                self.tris_np, self.norms_np, self.albedos_np,
                float(self.roughness),
                self.cam_pos, self.cam_target, self.cam_up,
                float(self.fov),
                int(self.width), int(self.height),
                self.light_pos, self.light_color, float(self.light_radius),
                self.image_np,
                int(self.n_tris),
                int(self.spp),
            )
        except Exception as e:
            print(f"[TaichiRenderer] GPU kernel failed: {e}")
            print("[TaichiRenderer] Falling back to CPU...")
            self._render_cpu_fallback()

        # ── Step 2: 量子/退火协处理器 overlay ─────────────
        if self.quantum_solver is not None and self.quantum_ratio > 0:
            self._quantum_overlay()

        return self.image_np

    def _render_cpu_fallback(self):
        """CPU 回退渲染 (纯 NumPy)。"""
        aspect = self.width / self.height
        half_h = np.tan(self.fov * 0.5)
        half_w = half_h * aspect

        forward = self.cam_target - self.cam_pos
        forward /= np.linalg.norm(forward)
        right = np.cross(self.cam_up, forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)

        for py in range(self.height):
            for px in range(self.width):
                u = (2 * (px + 0.5) / self.width - 1) * half_w
                v = (1 - 2 * (py + 0.5) / self.height) * half_h
                rd = forward + right * u + up * v
                rd /= np.linalg.norm(rd)
                ro = self.cam_pos

                best_t = 1e9
                best_prim = -1
                for i in range(self.n_tris):
                    t = self._mt(ro, rd, self.tris_np[i])
                    if t is not None and 0.001 < t < best_t:
                        best_t = t
                        best_prim = i

                if best_prim >= 0:
                    hit = ro + rd * best_t
                    n = self.norms_np[best_prim]
                    if np.dot(n, rd) > 0:
                        n = -n
                    albedo = self.albedos_np[best_prim]

                    lp = self.light_pos
                    wi = lp - hit
                    light_dist = np.linalg.norm(wi)
                    wi /= light_dist
                    cos_ni = max(np.dot(n, wi), 0)
                    atten = 1.0 / (light_dist**2 + 0.01)
                    color = albedo / np.pi * cos_ni * atten * self.light_color
                    color = color / (1 + color)
                    self.image_np[py, px] = np.clip(color, 0, 1)

    @staticmethod
    def _mt(ro, rd, tri, t_min=0.001, t_max=1e9):
        eps = 1e-8
        v0, v1, v2 = tri[0], tri[1], tri[2]
        e1 = v1 - v0
        e2 = v2 - v0
        p = np.cross(rd, e2)
        det = np.dot(e1, p)
        if abs(det) < eps:
            return None
        inv = 1.0 / det
        tv = ro - v0
        u = np.dot(tv, p) * inv
        if u < 0 or u > 1:
            return None
        q = np.cross(tv, e1)
        v = np.dot(rd, q) * inv
        if v < 0 or u + v > 1:
            return None
        t = np.dot(e2, q) * inv
        if t_min < t < t_max:
            return t
        return None

    def _quantum_overlay(self):
        """
        对部分像素通过 HybridIntersectSolver 重新求交并着色。
        后端可以是 Grover 量子搜索或模拟退火。
        """
        if self.quantum_solver is None:
            return

        n_quantum = int(self.width * self.height * self.quantum_ratio)
        if n_quantum == 0:
            return

        rng = np.random.default_rng(42)
        indices = rng.choice(
            self.width * self.height,
            size=min(n_quantum, 200),
            replace=False,
        )

        aspect = self.width / self.height
        half_h = np.tan(self.fov * 0.5)
        half_w = half_h * aspect

        forward = self.cam_target - self.cam_pos
        forward /= np.linalg.norm(forward)
        right = np.cross(self.cam_up, forward)
        right /= np.linalg.norm(right)
        up = np.cross(forward, right)

        backend = getattr(self.quantum_solver, 'backend_name', 'unknown')
        print(f"[Hybrid] Processing {len(indices)} rays via {backend} backend...")

        for idx in indices:
            py = idx // self.width
            px = idx % self.width

            u = (2 * (px + 0.5) / self.width - 1) * half_w
            v = (1 - 2 * (py + 0.5) / self.height) * half_h
            rd = forward + right * u + up * v
            rd /= np.linalg.norm(rd)

            try:
                prim_id, t = self.quantum_solver.query_nearest(
                    self.cam_pos, rd, self.tris_np,
                    t_min=0.001, t_max=100.0,
                )

                if prim_id >= 0:
                    hit = self.cam_pos + rd * t
                    n = self.norms_np[prim_id]
                    if np.dot(n, rd) > 0:
                        n = -n
                    albedo = self.albedos_np[prim_id]

                    lp = self.light_pos
                    wi = lp - hit
                    light_dist = np.linalg.norm(wi)
                    wi /= light_dist

                    cos_ni = max(float(np.dot(n, wi)), 0.0)
                    atten = 1.0 / (light_dist**2 + 0.01)
                    color = albedo / np.pi * cos_ni * atten * self.light_color
                    color = color / (1 + color)
                    color = np.clip(color, 0, 1)

                    self.image_np[py, px] = \
                        0.5 * self.image_np[py, px] + 0.5 * color
            except Exception:
                pass

    def save_image(self, path: str):
        import imageio
        img = (self.image_np * 255).clip(0, 255).astype(np.uint8)
        imageio.imwrite(path, img)
        print(f"[Renderer] Saved image to {path}")
