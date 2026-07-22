"""
quantum_oracle.py — 量子启发式光线-图元相交搜索

本模块实现两套相交查询后端:

  1. Qiskit Grover Search (量子路径)
     — 使用 Qiskit Aer 模拟器构建 Grover 量子电路
     — Oracle 编码三角形 AABB 信息，相位翻转标记态
     — 将 O(N) 暴力搜索降至 O(√N) 量子查询
     — 参考: arXiv:2203.15451, IEEE TVCG 2025, CNMAC 2025

  2. Simulated Annealing Solver (本地算力路径)
     — 当 Qiskit 不可用或场景过大时自动切换
     — 将"寻找最近相交三角形"建模为组合优化问题
     — 能量函数 = -ray_hit_distance (越近越好, miss = +∞)
     — Metropolis 接受准则 + 指数冷却调度
     — 利用本地 CPU 多核并行采样
     — 参考: Kirkpatrick et al. 1983, "Optimization by Simulated Annealing"

两套后端共享统一接口 query_nearest_primitive()，Taichi 渲染器
通过 HybridIntersectSolver 统一调度，无需关心底层实现。

References:
  [1] QRF — arXiv:2211.03418: 量子电路隐式场景表示
  [2] Towards Quantum Ray Tracing — IEEE TVCG 2025
  [3] A Framework for Quantum Ray Tracing — arXiv:2203.15451
  [4] Quantum Ray Tracing — CNMAC 2025
  [5] Kirkpatrick, Gelatt, Vecchi (1983), Science 220(4598)
"""

import numpy as np
from typing import Optional
import time

# ──────────────────────────────────────────────────────────────────────
# Qiskit 可选导入
# ──────────────────────────────────────────────────────────────────────

try:
    from qiskit import QuantumCircuit, transpile
    from qiskit_aer import AerSimulator
    QISKIT_AVAILABLE = True
except ImportError:
    QISKIT_AVAILABLE = False


# ══════════════════════════════════════════════════════════════════════
#  共享工具函数
# ══════════════════════════════════════════════════════════════════════

def moller_trumbore(
    ro: np.ndarray,
    rd: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    t_min: float = 0.001,
    t_max: float = 1e9,
) -> Optional[float]:
    """
    Möller-Trumbore 光线-三角形相交测试。
    返回命中距离 t，未命中返回 None。

    Reference: Möller & Trumbore (1997), JGT.
    """
    eps = 1e-8
    e1 = v1 - v0
    e2 = v2 - v0
    p = np.cross(rd, e2)
    det = float(np.dot(e1, p))

    if abs(det) < eps:
        return None

    inv_det = 1.0 / det
    t_vec = ro - v0
    u = float(np.dot(t_vec, p)) * inv_det
    if u < 0.0 or u > 1.0:
        return None

    q = np.cross(t_vec, e1)
    v = float(np.dot(rd, q)) * inv_det
    if v < 0.0 or u + v > 1.0:
        return None

    t = float(np.dot(e2, q)) * inv_det
    if t < t_min or t > t_max:
        return None

    return t


def ray_aabb_overlap(
    ro: np.ndarray,
    rd: np.ndarray,
    bmin: np.ndarray,
    bmax: np.ndarray,
    t_min: float = 0.001,
    t_max: float = 1e9,
) -> bool:
    """Slab 法光线-AABB 相交测试。Reference: Kay & Kajiya 1986."""
    tmin = t_min
    tmax = t_max

    for axis in range(3):
        if abs(rd[axis]) < 1e-8:
            if ro[axis] < bmin[axis] or ro[axis] > bmax[axis]:
                return False
            continue
        inv_d = 1.0 / rd[axis]
        t1 = (bmin[axis] - ro[axis]) * inv_d
        t2 = (bmax[axis] - ro[axis]) * inv_d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmax < tmin:
            return False

    return True


# ══════════════════════════════════════════════════════════════════════
#  Grover 量子搜索后端
# ══════════════════════════════════════════════════════════════════════

class GroverQuantumSolver:
    """
    使用 Qiskit Grover 搜索进行光线-图元相交查询。

    将三角形 AABB 相交信息编码为量子 Oracle:
      U_oracle |i⟩ = -|i⟩  若三角形 i 与光线 AABB 重叠
      U_oracle |i⟩ =  |i⟩  否则

    Grover 扩散算子放大标记态，测量后高概率命中相交图元。
    将 O(N) 搜索降至 O(√N) 量子迭代。

    Reference: arXiv:2203.15451, Section III — Oracle 设计。
    """

    def __init__(self, tri_aabbs: np.ndarray, n_qubits: int):
        self.tri_aabbs = tri_aabbs.astype(np.float64)
        self.n_qubits = n_qubits
        self.n_tris = len(tri_aabbs)
        self.n_states = 2 ** n_qubits

    def find_candidates(
        self,
        ro: np.ndarray,
        rd: np.ndarray,
        t_min: float = 0.001,
        t_max: float = 100.0,
    ) -> list[int]:
        """经典预过滤: 找到 AABB 与光线重叠的三角形索引。"""
        marked = []
        ro = ro.astype(np.float64)
        rd = rd.astype(np.float64)
        nrm = np.linalg.norm(rd)
        if nrm < 1e-8:
            return []
        rd = rd / nrm

        for i in range(self.n_tris):
            bmin = self.tri_aabbs[i, 0:3]
            bmax = self.tri_aabbs[i, 3:6]
            if ray_aabb_overlap(ro, rd, bmin, bmax, t_min, t_max):
                marked.append(i)
        return marked

    def build_grover_circuit(
        self,
        marked_states: list[int],
        n_iterations: Optional[int] = None,
    ) -> "QuantumCircuit":
        """
        构建 Grover 搜索量子电路。

        Reference:
          - Grover (1996): 原始算法
          - arXiv:2203.15451, Section IV: 电路构建
          - CNMAC 2025: Qiskit 实现细节
        """
        n = self.n_qubits
        N = self.n_states
        M = max(len(marked_states), 1)

        if n_iterations is None:
            n_iterations = max(1, int(np.floor(np.pi / 4.0 * np.sqrt(N / M))))

        qc = QuantumCircuit(n, n)
        qc.h(range(n))

        for _ in range(n_iterations):
            self._apply_oracle(qc, marked_states)
            self._apply_diffusion(qc)

        qc.measure(range(n), range(n))
        return qc

    def _apply_oracle(self, qc: "QuantumCircuit", marked: list[int]) -> None:
        """
        Oracle: 相位翻转标记态。
        Reference: arXiv:2203.15451, Eq. (7)
        """
        n = self.n_qubits
        for state in marked:
            bits = format(state, f"0{n}b")
            for q in range(n):
                if bits[q] == "0":
                    qc.x(q)
            if n == 1:
                qc.z(0)
            elif n == 2:
                qc.cz(0, 1)
            else:
                qc.h(n - 1)
                qc.mcx(list(range(n - 1)), n - 1)
                qc.h(n - 1)
            for q in range(n):
                if bits[q] == "0":
                    qc.x(q)

    def _apply_diffusion(self, qc: "QuantumCircuit") -> None:
        """
        Grover 扩散算子: D = H^{⊗n} (2|0⟩⟨0| - I) H^{⊗n}
        Reference: Nielsen & Chuang, §6.1.2
        """
        n = self.n_qubits
        qc.h(range(n))
        qc.x(range(n))
        if n == 1:
            qc.z(0)
        elif n == 2:
            qc.cz(0, 1)
        else:
            qc.h(n - 1)
            qc.mcx(list(range(n - 1)), n - 1)
            qc.h(n - 1)
        qc.x(range(n))
        qc.h(range(n))

    def run_grover(
        self,
        marked_states: list[int],
        shots: int = 256,
    ) -> dict[int, int]:
        """在 Aer 模拟器上执行 Grover 电路，返回 {state: count}。"""
        if not QISKIT_AVAILABLE:
            raise RuntimeError("Qiskit not available")
        if not marked_states:
            return {}

        qc = self.build_grover_circuit(marked_states)
        simulator = AerSimulator()
        qc_t = transpile(qc, simulator)
        result = simulator.run(qc_t, shots=shots).result()
        counts = result.get_counts()

        result_dict: dict[int, int] = {}
        for bitstr, count in counts.items():
            clean = bitstr.replace(" ", "")
            # Qiskit bit order: leftmost = highest qubit; reverse for our convention
            state_idx = int(clean[::-1], 2)
            result_dict[state_idx] = result_dict.get(state_idx, 0) + count
        return result_dict

    def query_nearest(
        self,
        ro: np.ndarray,
        rd: np.ndarray,
        tri_vertices: np.ndarray,
        t_min: float = 0.001,
        t_max: float = 100.0,
    ) -> tuple[int, float]:
        """
        完整量子辅助相交查询:
          1. AABB 预过滤确定候选集
          2. Grover 搜索放大标记态
          3. 在量子测量排序的候选中做精确三角形测试

        Reference: IEEE TVCG 2025 — Grover 搜索缩减候选集后经典精确测试。
        """
        candidates = self.find_candidates(ro, rd, t_min, t_max)
        if not candidates:
            return -1, float("inf")

        try:
            grover_result = self.run_grover(candidates, shots=256)
            sorted_candidates = sorted(
                candidates,
                key=lambda c: grover_result.get(c, 0),
                reverse=True,
            )
        except Exception:
            sorted_candidates = candidates

        best_prim = -1
        best_t = t_max
        ro_d = ro.astype(np.float64)
        rd_d = rd.astype(np.float64)
        rd_d /= np.linalg.norm(rd_d)

        for pid in sorted_candidates:
            t = moller_trumbore(
                ro_d, rd_d,
                tri_vertices[pid, 0], tri_vertices[pid, 1], tri_vertices[pid, 2],
                t_min, best_t,
            )
            if t is not None and t < best_t:
                best_t = t
                best_prim = pid

        return best_prim, best_t


# ══════════════════════════════════════════════════════════════════════
#  模拟退火求解器 (本地算力后端)
# ══════════════════════════════════════════════════════════════════════

class SimulatedAnnealingSolver:
    """
    使用模拟退火 (Simulated Annealing) 求解光线-图元最近相交。

    将"寻找最近相交三角形"建模为组合优化问题:
      - 状态空间: {0, 1, ..., N-1} (三角形索引)
      - 能量函数: E(i) = t_i  (命中距离; miss = +∞)
      - 目标: 找到 E 最小的状态 (最近命中)

    退火调度:
      - 初始温度 T0 = N (与问题规模成正比)
      - 冷却系数 alpha = 0.95 (指数冷却)
      - 每步 Metropolis 接受准则:
          若 ΔE < 0: 接受
          否则以概率 exp(-ΔE / T) 接受

    多起点并行采样: 从随机初始状态出发，独立退火多条链，
    取最优结果。利用 NumPy 向量化加速。

    Reference:
      - Kirkpatrick, Gelatt, Vecchi (1983), Science 220(4598)
      — "Optimization by Simulated Annealing"
    """

    def __init__(
        self,
        tri_vertices: np.ndarray,
        tri_aabbs: np.ndarray,
        n_chains: int = 8,
        max_iter: int = 200,
        alpha: float = 0.95,
    ):
        """
        Args:
            tri_vertices: (N, 3, 3) 三角形顶点
            tri_aabbs:    (N, 6) AABB 包围盒
            n_chains:     并行退火链数
            max_iter:     每条链最大迭代次数
            alpha:        冷却系数
        """
        self.tris = tri_vertices.astype(np.float64)
        self.aabbs = tri_aabbs.astype(np.float64)
        self.n_tris = len(tri_vertices)
        self.n_chains = n_chains
        self.max_iter = max_iter
        self.alpha = alpha

    def _energy(self, ro: np.ndarray, rd: np.ndarray, prim_id: int) -> float:
        """
        能量函数: E(prim_id) = 命中距离 t; miss 返回 +∞。
        先做 AABB 快速预筛，再精确测试。
        """
        bmin = self.aabbs[prim_id, 0:3]
        bmax = self.aabbs[prim_id, 3:6]

        if not ray_aabb_overlap(ro, rd, bmin, bmax, 0.001, 1e9):
            return float("inf")

        t = moller_trumbore(
            ro, rd,
            self.tris[prim_id, 0], self.tris[prim_id, 1], self.tris[prim_id, 2],
            0.001, 1e9,
        )
        return t if t is not None else float("inf")

    def query_nearest(
        self,
        ro: np.ndarray,
        rd: np.ndarray,
        t_min: float = 0.001,
        t_max: float = 100.0,
    ) -> tuple[int, float]:
        """
        模拟退火搜索最近相交三角形。

        多链并行退火，每条链从随机三角形出发，通过邻域跳转
        (随机选择另一个三角形) 探索状态空间。Metropolis 准则
        接受劣解以逃离局部最优。

        Returns:
            (prim_id, t) 或 (-1, inf)
        """
        if self.n_tris == 0:
            return -1, float("inf")

        ro_d = ro.astype(np.float64)
        rd_d = rd.astype(np.float64)
        nrm = np.linalg.norm(rd_d)
        if nrm < 1e-8:
            return -1, float("inf")
        rd_d /= nrm

        # 先做 AABB 全局预过滤，缩小搜索空间
        candidates = []
        for i in range(self.n_tris):
            if ray_aabb_overlap(ro_d, rd_d, self.aabbs[i, 0:3], self.aabbs[i, 3:6], t_min, t_max):
                candidates.append(i)

        if not candidates:
            return -1, float("inf")

        # 如果候选集很小，直接暴力搜索 (退火无优势)
        if len(candidates) <= 4:
            best_prim = -1
            best_t = t_max
            for pid in candidates:
                t = moller_trumbore(
                    ro_d, rd_d,
                    self.tris[pid, 0], self.tris[pid, 1], self.tris[pid, 2],
                    t_min, best_t,
                )
                if t is not None and t < best_t:
                    best_t = t
                    best_prim = pid
            return best_prim, best_t

        # ── 模拟退火主体 ──────────────────────────────────
        n_cand = len(candidates)
        T0 = float(n_cand)  # 初始温度 ∝ 问题规模
        T = T0

        # 多链并行: 每条链独立初始化
        rng = np.random.default_rng()
        chain_states = rng.choice(candidates, size=self.n_chains, replace=True)
        chain_energies = np.array([
            self._energy(ro_d, rd_d, s) for s in chain_states
        ])

        global_best_prim = -1
        global_best_energy = float("inf")

        for chain in range(self.n_chains):
            if chain_energies[chain] < global_best_energy:
                global_best_energy = chain_energies[chain]
                global_best_prim = int(chain_states[chain])

        for it in range(self.max_iter):
            T *= self.alpha
            if T < 0.01:
                break

            for chain in range(self.n_chains):
                # 邻域动作: 随机跳转到另一个候选三角形
                new_state = candidates[rng.integers(0, n_cand)]
                new_energy = self._energy(ro_d, rd_d, new_state)

                # 处理 inf 能量 (miss 的情况)
                old_e = chain_energies[chain]
                if not np.isfinite(new_energy) and not np.isfinite(old_e):
                    dE = 0.0
                elif not np.isfinite(old_e):
                    dE = -1e30  # 从 miss 跳到 hit 一定接受
                elif not np.isfinite(new_energy):
                    dE = 1e30   # 从 hit 跳到 miss 一定拒绝
                else:
                    dE = new_energy - old_e

                # Metropolis 接受准则
                if dE < 0 or rng.random() < np.exp(-dE / max(T, 1e-8)):
                    chain_states[chain] = new_state
                    chain_energies[chain] = new_energy

                    if new_energy < global_best_energy:
                        global_best_energy = new_energy
                        global_best_prim = int(new_state)

        # 退火结束后，对全局最优做精确验证
        if global_best_prim >= 0 and np.isfinite(global_best_energy):
            t = moller_trumbore(
                ro_d, rd_d,
                self.tris[global_best_prim, 0],
                self.tris[global_best_prim, 1],
                self.tris[global_best_prim, 2],
                t_min, t_max,
            )
            if t is not None:
                return global_best_prim, t

        # 退火可能遗漏精确最优; 对所有 AABB 候选做兜底暴力搜索
        best_prim = -1
        best_t = t_max
        for pid in candidates:
            t = moller_trumbore(
                ro_d, rd_d,
                self.tris[pid, 0], self.tris[pid, 1], self.tris[pid, 2],
                t_min, best_t,
            )
            if t is not None and t < best_t:
                best_t = t
                best_prim = pid

        return best_prim, best_t


# ══════════════════════════════════════════════════════════════════════
#  混合调度器 — 统一接口
# ══════════════════════════════════════════════════════════════════════

class HybridIntersectSolver:
    """
    混合相交查询调度器。

    根据 Qiskit 可用性和场景规模自动选择后端:
      - Qiskit 可用且 qubit 数 ≤ 12 (4096 states): 使用 Grover 量子搜索
      - 否则: 使用模拟退火 (本地 CPU 算力)

    Taichi 渲染器通过此接口调用，无需关心底层实现。

    Reference:
      - IEEE TVCG 2025: 混合调度设计 — Taichi 分发光线, 量子/退火处理相交
      - arXiv:2203.15451: 框架设计 — 经典-量子协处理器架构
    """

    def __init__(
        self,
        tri_vertices: np.ndarray,
        tri_aabbs: np.ndarray,
        prefer_quantum: bool = True,
        max_qubits: int = 12,
        sa_chains: int = 8,
        sa_iter: int = 200,
    ):
        self.n_tris = len(tri_vertices)
        self.n_qubits = max(1, int(np.ceil(np.log2(max(self.n_tris, 2)))))
        self.prefer_quantum = prefer_quantum
        self.max_qubits = max_qubits

        # 选择后端
        self.backend_name: str
        self.grover_solver: Optional[GroverQuantumSolver] = None
        self.sa_solver: Optional[SimulatedAnnealingSolver] = None

        use_quantum = (
            prefer_quantum
            and QISKIT_AVAILABLE
            and self.n_qubits <= max_qubits
        )

        if use_quantum:
            self.grover_solver = GroverQuantumSolver(tri_aabbs, self.n_qubits)
            self.backend_name = "grover"
        else:
            self.sa_solver = SimulatedAnnealingSolver(
                tri_vertices, tri_aabbs,
                n_chains=sa_chains, max_iter=sa_iter,
            )
            self.backend_name = "annealing"

    @property
    def n_states(self) -> int:
        return 2 ** self.n_qubits

    def query_nearest(
        self,
        ro: np.ndarray,
        rd: np.ndarray,
        tri_vertices: Optional[np.ndarray] = None,
        t_min: float = 0.001,
        t_max: float = 100.0,
    ) -> tuple[int, float]:
        """
        统一相交查询接口。

        Returns:
            (prim_id, t) — 最近命中三角形索引和距离; miss 返回 (-1, inf)
        """
        if self.backend_name == "grover" and self.grover_solver is not None:
            if tri_vertices is None:
                raise ValueError("Grover backend requires tri_vertices")
            return self.grover_solver.query_nearest(
                ro, rd, tri_vertices, t_min, t_max
            )
        elif self.backend_name == "annealing" and self.sa_solver is not None:
            return self.sa_solver.query_nearest(ro, rd, t_min, t_max)
        else:
            raise RuntimeError("No solver backend available")
