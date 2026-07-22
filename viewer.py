#!/usr/bin/env python3
"""
viewer.py - Taichi Interactive Render GUI (Blender-style controls)

Controls:
  Left-drag     - Orbit camera
  Right-drag    - Pan camera
  Wheel         - Zoom
  1 / 2 / 4     - MSAA level (off / 4x / 16x)
  L             - Cycle light position
  R             - Reset camera
  S             - Save screenshot
  ESC           - Quit
"""

import numpy as np
import taichi as ti
import math
import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from taichi_renderer import render_kernel
from render_cornell import build_cornell_box

# --- Taichi init ---
try:
    ti.init(arch=ti.cuda, fallback_arch=ti.cpu, device_memory_GB=2.0)
except Exception:
    ti.init(arch=ti.cpu)


# ==================================================================
#  Orbit Camera (Blender-style)
# ==================================================================

class OrbitCamera:
    """Orbit camera with spherical coordinates around a target point."""

    def __init__(self, target=(0.5, 0.5, 0.5), dist=1.8, azim=0.0, elev=0.0):
        self.target = np.array(target, dtype=np.float32)
        self.dist = float(dist)
        self.azim = float(azim)   # horizontal angle (radians)
        self.elev = float(elev)   # vertical angle (radians)
        self.fov = math.radians(50)
        self.up = np.array([0, 1, 0], dtype=np.float32)

    def position(self) -> np.ndarray:
        """Compute camera position from spherical coordinates."""
        cx = self.target[0] + self.dist * math.cos(self.elev) * math.sin(self.azim)
        cy = self.target[1] + self.dist * math.sin(self.elev)
        cz = self.target[2] + self.dist * math.cos(self.elev) * math.cos(self.azim)
        return np.array([cx, cy, cz], dtype=np.float32)

    def orbit(self, dx: float, dy: float):
        """Rotate camera around target (left-drag)."""
        self.azim -= dx * 0.01
        self.elev += dy * 0.01
        # Clamp elevation to avoid gimbal flip
        self.elev = max(-1.5, min(1.5, self.elev))

    def pan(self, dx: float, dy: float):
        """Pan target point (right-drag)."""
        pos = self.position()
        forward = self.target - pos
        forward = forward / (np.linalg.norm(forward) + 1e-8)
        right = np.cross(self.up, forward)
        right = right / (np.linalg.norm(right) + 1e-8)
        up = np.cross(forward, right)
        self.target -= right * dx * 0.003 * self.dist
        self.target += up * dy * 0.003 * self.dist

    def zoom(self, delta: float):
        """Zoom via scroll wheel."""
        self.dist *= (1.0 + delta * 0.001)
        self.dist = max(0.3, min(10.0, self.dist))

    def reset(self):
        """Reset to default view."""
        self.target = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        self.dist = 1.8
        self.azim = 0.0
        self.elev = 0.0


# ==================================================================
#  Light Presets
# ==================================================================

LIGHT_PRESETS = [
    ("Ceiling",  np.array([0.5, 0.999, 0.5],  dtype=np.float32),
     np.array([18.0, 16.0, 14.0], dtype=np.float32), 0.12),
    ("Front",    np.array([0.5, 0.5, -0.95],  dtype=np.float32),
     np.array([12.0, 12.0, 15.0], dtype=np.float32), 0.15),
    ("Corner",   np.array([0.2, 0.8, 0.2],    dtype=np.float32),
     np.array([16.0, 14.0, 10.0], dtype=np.float32), 0.10),
    ("Side",     np.array([0.95, 0.5, 0.5],   dtype=np.float32),
     np.array([14.0, 15.0, 12.0], dtype=np.float32), 0.12),
]


# ==================================================================
#  Interactive Viewer
# ==================================================================

class Viewer:
    """Taichi GUI interactive renderer."""

    def __init__(self, width=512, height=512):
        self.W = width
        self.H = height

        # Build Cornell Box scene
        tris, norms, albedos, rough = build_cornell_box()
        self.tris = tris.astype(np.float32)
        self.norms = norms.astype(np.float32)
        self.albedos = albedos.astype(np.float32)
        self.rough = float(rough)
        self.n_tris = len(tris)

        # Camera
        self.cam = OrbitCamera(target=(0.5, 0.5, 0.5), dist=1.8, azim=0.0, elev=0.0)

        # Light
        self.light_idx = 0
        self._update_light()

        # Render settings
        self.spp = 1  # MSAA: 1=off, 2=4x, 4=16x
        self.image = np.zeros((self.H, self.W, 3), dtype=np.float32)

        # GUI state
        self.running = True
        self.frame_count = 0
        self.last_fps_time = time.time()
        self.fps = 0.0
        self.needs_render = True

        # Mouse state
        self.mouse_pos = (0, 0)
        self.prev_mouse_pos = (0, 0)

    def _update_light(self):
        name, pos, color, radius = LIGHT_PRESETS[self.light_idx]
        self.light_name = name
        self.light_pos = pos
        self.light_color = color
        self.light_radius = radius

    def render_frame(self):
        """Execute one render pass."""
        cam_pos = self.cam.position()
        render_kernel(
            self.tris, self.norms, self.albedos,
            float(self.rough),
            cam_pos, self.cam.target, self.cam.up,
            float(self.cam.fov),
            int(self.W), int(self.H),
            self.light_pos, self.light_color, float(self.light_radius),
            self.image,
            int(self.n_tris),
            int(self.spp),
        )

    def run(self):
        """Main event loop."""
        self.gui = ti.GUI(
            "Paralith-Q Renderer",
            res=(self.W, self.H),
            fast_gui=True,
        )

        print("Viewer started. Controls:")
        print("  Left-drag  = Orbit")
        print("  Right-drag = Pan")
        print("  Wheel      = Zoom")
        print("  1/2/4      = MSAA off/4x/16x")
        print("  L          = Cycle light")
        print("  R          = Reset camera")
        print("  S          = Screenshot")
        print("  ESC        = Quit")
        print()

        while self.running:
            # --- Event handling ---
            for e in self.gui.get_events(ti.GUI.PRESS):
                if e.key == ti.GUI.ESCAPE:
                    self.running = False
                elif e.key == 'r':
                    self.cam.reset()
                    self.needs_render = True
                    print("  Camera reset")
                elif e.key == 'l':
                    self.light_idx = (self.light_idx + 1) % len(LIGHT_PRESETS)
                    self._update_light()
                    self.needs_render = True
                    print(f"  Light: {self.light_name}")
                elif e.key == '1':
                    self.spp = 1
                    self.needs_render = True
                    print("  MSAA: off")
                elif e.key == '2':
                    self.spp = 2
                    self.needs_render = True
                    print("  MSAA: 4x")
                elif e.key == '4':
                    self.spp = 4
                    self.needs_render = True
                    print("  MSAA: 16x")
                elif e.key == 's':
                    self.save_screenshot()

            # Mouse movement (orbit / pan)
            curr_pos = self.gui.get_cursor_pos()
            curr_px = int(curr_pos[0] * self.W)
            curr_py = int(curr_pos[1] * self.H)

            if self.gui.is_pressed(ti.GUI.LMB):
                dx = curr_px - self.prev_mouse_pos[0]
                dy = curr_py - self.prev_mouse_pos[1]
                if dx != 0 or dy != 0:
                    self.cam.orbit(dx, dy)
                    self.needs_render = True
            elif self.gui.is_pressed(ti.GUI.RMB):
                dx = curr_px - self.prev_mouse_pos[0]
                dy = curr_py - self.prev_mouse_pos[1]
                if dx != 0 or dy != 0:
                    self.cam.pan(dx, dy)
                    self.needs_render = True

            self.prev_mouse_pos = (curr_px, curr_py)

            # Wheel zoom
            for e in self.gui.get_events(ti.GUI.WHEEL):
                self.cam.zoom(e.delta)
                self.needs_render = True

            # --- Render ---
            if self.needs_render:
                t0 = time.time()
                self.render_frame()
                t1 = time.time()
                self.render_time = t1 - t0
                self.needs_render = False

            # --- Display ---
            self.gui.set_image(self.image)

            # HUD overlay
            cam_pos = self.cam.position()
            hud_lines = [
                f"FPS: {self.fps:.0f}  Render: {self.render_time:.3f}s",
                f"Camera: ({cam_pos[0]:.2f}, {cam_pos[1]:.2f}, {cam_pos[2]:.2f})",
                f"Dist: {self.cam.dist:.2f}  Azim: {math.degrees(self.cam.azim):.0f}  Elev: {math.degrees(self.cam.elev):.0f}",
                f"Light: {self.light_name}  MSAA: {self.spp}x{self.spp}={'off' if self.spp==1 else 'on'}",
                "[L-drag]Orbit [R-drag]Pan [Wheel]Zoom [L]Light [R]Reset [S]Save [ESC]Quit",
            ]
            for i, line in enumerate(hud_lines):
                self.gui.text(
                    (0.01, 0.01 + i * 0.035),
                    line,
                    font_size=14,
                    color=(1, 1, 1),
                )

            self.gui.show()

            # FPS counter
            self.frame_count += 1
            now = time.time()
            if now - self.last_fps_time > 0.5:
                self.fps = self.frame_count / (now - self.last_fps_time)
                self.frame_count = 0
                self.last_fps_time = now

        self.gui.close()
        print("Viewer closed.")

    def save_screenshot(self):
        """Save current frame as PNG."""
        import imageio
        out_dir = os.path.dirname(os.path.abspath(__file__))
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(out_dir, f"screenshot_{ts}.png")
        img = (self.image * 255).clip(0, 255).astype(np.uint8)
        imageio.imwrite(out_path, img)
        print(f"  Screenshot saved: {out_path}")


# ==================================================================
#  Entry
# ==================================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Paralith-Q Interactive Viewer")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    args = parser.parse_args()

    viewer = Viewer(width=args.width, height=args.height)
    viewer.run()
