"""
disney_brdf.py — Disney Principled BRDF (2012)

Implements the Disney "Principled" BRDF as described in:
    Burley, B. "Physically-Based Shading at Disney" (SIGGRAPH 2012)

The BRDF is a linear combination of:
  1. Diffuse (base + subsurface)
  2. Specular (GGX microfacet)
  3. Clearcoat (GGX with fixed roughness)

All functions are implemented in pure Python/NumPy first for
correctness, and the critical hot path is ported to Taichi @ti.func
in taichi_renderer.py for GPU execution.

References:
  - Burley 2012: SIGGRAPH Course Notes
  - Heitz 2014: "Understanding the Masking-Shadowing Function in
    Microfacet-Based BRDFs" (Smith G2 with height correlation)
"""

from __future__ import annotations

import numpy as np

# ──────────────────────────────────────────────────────────────────────
# Disney Material Parameters
# ──────────────────────────────────────────────────────────────────────

class DisneyMaterial:
    """
    Container for Disney principled BRDF parameters.
    All values in [0, 1] unless otherwise noted.

    Reference: Burley 2012, Table 1.
    """
    def __init__(
        self,
        base_color=(0.8, 0.8, 0.8),
        metallic=0.0,
        subsurface=0.0,
        specular=0.5,
        roughness=0.5,
        specular_tint=0.0,
        anisotropic=0.0,
        sheen=0.0,
        sheen_tint=0.5,
        clearcoat=0.0,
        clearcoat_gloss=1.0,
    ):
        self.base_color = np.array(base_color, dtype=np.float32)
        self.metallic = float(metallic)
        self.subsurface = float(subsurface)
        self.specular = float(specular)
        self.roughness = float(roughness)
        self.specular_tint = float(specular_tint)
        self.anisotropic = float(anisotropic)
        self.sheen = float(sheen)
        self.sheen_tint = float(sheen_tint)
        self.clearcoat = float(clearcoat)
        self.clearcoat_gloss = float(clearcoat_gloss)

    def to_array(self) -> np.ndarray:
        """Pack into a flat array for Taichi upload."""
        return np.array([
            *self.base_color,       # 0-2
            self.metallic,           # 3
            self.subsurface,         # 4
            self.specular,           # 5
            self.roughness,          # 6
            self.specular_tint,      # 7
            self.anisotropic,        # 8
            self.sheen,              # 9
            self.sheen_tint,         # 10
            self.clearcoat,          # 11
            self.clearcoat_gloss,    # 12
        ], dtype=np.float32)


# ──────────────────────────────────────────────────────────────────────
# Math Helpers (NumPy reference implementations)
# ──────────────────────────────────────────────────────────────────────

def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else v


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _pow5(x: float) -> float:
    """x^5 — Schlick Fresnel uses this frequently."""
    x2 = x * x
    return x2 * x2 * x


# ──────────────────────────────────────────────────────────────────────
# GGX / Smith G2 / Schlick Fresnel
# ──────────────────────────────────────────────────────────────────────

def ggx_d(wh: np.ndarray, n: np.ndarray, alpha: float) -> float:
    """
    GGX (Trowbridge-Reitz) normal distribution function D.
    Reference: Walter et al. 2007, Eq. 33.

    D(wh) = alpha^2 / (pi * ((n·wh)^2 * (alpha^2 - 1) + 1)^2)
    """
    cos_nh = _clamp(float(np.dot(n, wh)))
    if cos_nh <= 0:
        return 0.0
    a2 = alpha * alpha
    denom = cos_nh * cos_nh * (a2 - 1.0) + 1.0
    return a2 / (np.pi * denom * denom)


def smith_g2(wi: np.ndarray, wo: np.ndarray, wh: np.ndarray,
             n: np.ndarray, alpha: float) -> float:
    """
    Smith joint masking-shadowing G2 with height correlation
    (Heitz 2014 — "Understanding the Masking-Shadowing Function").
    This is the correlated (separator) version recommended by Heitz.

    G2(wi, wo) = 1 / (1 + Λ(wi) + Λ(wo))
    where Λ(v) = (-1 + sqrt(1 + alpha^2 * tan^2(θ_v))) / 2
    """
    def lambda_v(v: np.ndarray) -> float:
        cos_nv = _clamp(float(np.dot(n, v)))
        if cos_nv <= 0:
            return 1e6  # effectively infinite → G=0
        tan2_nv = (1.0 - cos_nv * cos_nv) / (cos_nv * cos_nv)
        return (-1.0 + np.sqrt(1.0 + alpha * alpha * tan2_nv)) * 0.5

    lv = lambda_v(wi)
    lo = lambda_v(wo)
    return 1.0 / (1.0 + lv + lo)


def schlick_fresnel(cos_theta: float, f0: float) -> float:
    """
    Schlick approximation of Fresnel reflectance.
    F = f0 + (1 - f0) * (1 - cosθ)^5
    """
    return f0 + (1.0 - f0) * _pow5(1.0 - _clamp(cos_theta))


# ──────────────────────────────────────────────────────────────────────
# Disney BRDF Evaluation (reference, pure NumPy)
# ──────────────────────────────────────────────────────────────────────

def disney_brdf_eval(
    wi: np.ndarray,
    wo: np.ndarray,
    n: np.ndarray,
    mat: DisneyMaterial,
) -> np.ndarray:
    """
    Evaluate the Disney principled BRDF.

    Args:
        wi: incoming (light) direction, normalized
        wo: outgoing (view) direction, normalized
        n:  surface normal, normalized
        mat: DisneyMaterial

    Returns:
        RGB reflectance (np.ndarray shape (3,))
    """
    # Ensure wi and wo are on the same side as n
    if np.dot(wi, n) <= 0 or np.dot(wo, n) <= 0:
        return np.zeros(3, dtype=np.float32)

    wh = _normalize(wi + wo)
    cos_ni = _clamp(float(np.dot(n, wi)))
    cos_no = _clamp(float(np.dot(wo, n)))
    cos_nh = _clamp(float(np.dot(n, wh)))
    cos_wo_wh = _clamp(float(np.dot(wo, wh)))

    # ── Parameter remapping ───────────────────────────────
    roughness = _clamp(mat.roughness)
    alpha = roughness * roughness  # Disney uses alpha = roughness^2

    # ── Diffuse (Burley 2012, Section 5.3) ────────────────
    fd90 = 0.5 + 2.0 * cos_wo_wh * cos_wo_wh * alpha
    fi = (1.0 - _pow5(cos_ni)) * (fd90 - 1.0) + 1.0
    fo = (1.0 - _pow5(cos_no)) * (fd90 - 1.0) + 1.0
    diffuse = mat.base_color / np.pi * fi * fo

    # Subsurface approximation
    ss90 = fd90 * 0.5 + 0.5
    ssi = (1.0 - _pow5(cos_ni)) * (ss90 - 1.0) + 1.0
    sso = (1.0 - _pow5(cos_no)) * (ss90 - 1.0) + 1.0
    subsurface = mat.base_color / np.pi * ssi * sso * mat.subsurface

    # Blend diffuse and subsurface
    diff_total = diffuse * (1.0 - mat.subsurface) + subsurface

    # ── Specular (GGX microfacet) ─────────────────────────
    # f0 from specular parameter (default 0.5 → 0.08 dielectric)
    f0 = 0.08 * mat.specular
    # Tint f0 toward base color if specular_tint > 0
    tint = _normalize(mat.base_color) if np.sum(mat.base_color) > 1e-6 \
           else np.array([1.0, 1.0, 1.0])
    f0_rgb = f0 * (1.0 - mat.specular_tint) + \
             f0 * mat.specular_tint * tint + \
             mat.base_color * mat.metallic

    fresnel = schlick_fresnel(cos_wo_wh, 1.0)  # scalar for simplification
    fresnel_rgb = f0_rgb + (1.0 - f0_rgb) * _pow5(1.0 - cos_wo_wh)

    d = ggx_d(wh, n, alpha)
    g = smith_g2(wi, wo, wh, n, alpha)

    denom = 4.0 * cos_ni * cos_no + 1e-7
    specular = fresnel_rgb * (d * g / denom)

    # Blend: metallic mixes between diffuse and specular
    result = diff_total * (1.0 - mat.metallic) + specular

    # ── Clearcoat (Burley 2012, Section 5.5) ──────────────
    if mat.clearcoat > 0:
        cc_alpha = _lerp(0.1, 0.001, mat.clearcoat_gloss)  # roughness ~0.1..0.001
        cc_d = ggx_d(wh, n, cc_alpha)
        cc_g = smith_g2(wi, wo, wh, n, cc_alpha)
        cc_f0 = 0.04  # F0 for clearcoat (ior ~1.5)
        cc_f = cc_f0 + (1.0 - cc_f0) * _pow5(1.0 - cos_wo_wh)
        cc = cc_d * cc_g * cc_f / (4.0 * cos_ni * cos_no + 1e-7)
        result = result * (1.0 - mat.clearcoat * 0.25) + \
                 np.array([1.0, 1.0, 1.0], dtype=np.float32) * cc * mat.clearcoat

    return result.astype(np.float32)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


# ──────────────────────────────────────────────────────────────────────
# Preset materials
# ──────────────────────────────────────────────────────────────────────

PRESETS = {
    "white_diffuse": DisneyMaterial(
        base_color=(0.9, 0.9, 0.9), roughness=0.8
    ),
    "red_wall": DisneyMaterial(
        base_color=(0.7, 0.1, 0.1), roughness=0.6
    ),
    "green_wall": DisneyMaterial(
        base_color=(0.1, 0.7, 0.1), roughness=0.6
    ),
    "metallic_gold": DisneyMaterial(
        base_color=(1.0, 0.85, 0.4), metallic=1.0, roughness=0.2, specular=0.8
    ),
    "clearcoat_plastic": DisneyMaterial(
        base_color=(0.8, 0.8, 0.9), roughness=0.3, clearcoat=0.8, clearcoat_gloss=0.9
    ),
}
