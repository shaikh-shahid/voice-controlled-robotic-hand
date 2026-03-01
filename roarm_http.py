# roarm_http.py
import json
import math
import time
import urllib.parse
from typing import Dict, Tuple

import requests


# -----------------------------------------------------------------------------
# WORKSPACE LIMITS (in mm) – RoArm-M2-S uses base frame: X forward, Y left, Z up
# -----------------------------------------------------------------------------
# Set to None to disable clamping (robot/firmware may still enforce their own).
# Otherwise use a dict with (min, max) per axis. How to find values for your table:
#
# 1. Bump test (safest): Enable limits with a wide range (or set to None), run
#    "init", then use the web UI or CLI to move slowly along each axis until the
#    arm barely reaches a comfortable limit (no strain, no hitting the table).
#    Note the (x,y,z) at those positions and set WORKSPACE_LIMITS to stay inside them.
#
# 2. From specs: Check Waveshare RoArm-M2-S docs for "working range" or "reach".
#    Coordinates are from the base: X = forward from base, Y = left/right, Z = height.
#    If the arm is clamped at the table edge, the table adds constraints (e.g. don’t
#    go below table height for Z, or past the table front for X).
#
# 3. Conservative box: Keep the arm in a smaller box than max reach so you have
#    margin (e.g. x 80–380, y ±180, z 60–280) and widen after testing.
# -----------------------------------------------------------------------------
# Conservative defaults to prevent unsafe motions (e.g. negative Z).
# Adjust these after testing on your table/setup.
#WORKSPACE_LIMITS: Dict[str, Tuple[float, float]] | None = {
   # "x": (80.0, 380.0),     # forward from base
  #  "y": (-180.0, 180.0),   # left/right
 #   "z": (60.0, 280.0),     # height (keep above table if base is on table)
#}
WORKSPACE_LIMITS = None

# When WORKSPACE_LIMITS is None, this pose is used for first relative move and init.
DEFAULT_INIT_POSE: Tuple[float, float, float] = (200.0, 0.0, 175.0)

# Default step sizes for relative teleop-style moves (in millimetres and radians).
# These are intentionally conservative to avoid hitting joint limits too quickly.
# You can increase them if you want bigger motions per voice/keyboard command.
STEP_XY: float = 20.0   # left/right/forward/back (mm per step)
STEP_Z: float = 20.0    # up/down (mm per step)
STEP_ROT: float = 0.3   # base rotation step in radians (~17.2°)

# Base joint (joint 1) angle limits in radians (approx. -180° to 180°)
BASE_ANGLE_LIMITS: Tuple[float, float] = (-math.pi, math.pi)

# NOTE ABOUT CLAMP / GRIPPER CONTROL
# ----------------------------------
# RoArm‑M2‑S clamp/wrist is controlled by an angle in radians:
# - Via Cartesian XYZ+T command:  T = 1041, field "t"
# - Or via dedicated EOAT command: T = 106, field "cmd"
# Clamp range is about 1.08–3.14 rad:
#   - Near 3.14 rad → clamp closed
#   - Decreasing toward 1.08 rad → clamp opens
#
# For simple open/close we use the dedicated EOAT command (T=106) with
# fixed angles in this safe range.
EOAT_OPEN_ANGLE: float = 1.20   # more open
EOAT_CLOSE_ANGLE: float = 3.14  # fully closed


class RoArmHTTP:
    """
    Simple HTTP JSON client for RoArm-M2-S.

    - Uses GET: ``http://<ip>/js?json=<urlencoded JSON>`` as per
      "Python HTTP Request Communication".
    - Uses ``CMD_XYZT_DIRECT_CTRL`` (``T = 1041``) for Cartesian control
      with fields ``x``, ``y``, ``z``, ``t`` as per "JSON Command Meaning".
    """

    def __init__(self, ip: str, disable_defa: bool = False):
        # e.g. "192.168.4.1"
        self.ip = ip
        self.base_url = f"http://{ip}/js?json="

        # Keep a rough track of current pose (x,y,z,t) for relative moves.
        # IMPORTANT: We don't know the robot's actual starting position, so
        # we initialize to None and only track position after first move.
        # This prevents sending unexpected moves on startup.
        self.x: float | None = None
        self.y: float | None = None
        self.z: float | None = None
        # Initialize t (EOAT clamp angle) to closed position (3.14 rad)
        # This prevents the clamp from opening on first move
        self.t: float = EOAT_CLOSE_ANGLE
        
        # Flag to track if we've made any moves yet
        self._has_moved = False
        # Track base joint angle (joint 1) in radians
        self.base_angle: float = 0.0
        
        # Enable/disable state - robot starts enabled
        self._enabled = True

        # Best-effort fault tracking for UI/voice feedback
        self.last_fault_time: float | None = None
        self.last_fault_msg: str | None = None
        
        # Always reset joint PID to defaults on startup to avoid any
        # stale tuning from previous sessions.
        try:
            self.reset_pid()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[ROBOT] Warning: failed to reset PID: {exc}")

        # Optionally disable DEFA (Dynamic External Force Adaptation).
        # NOTE: Some firmwares reset DEFA state during PID reset, so we
        # apply DEFA disable AFTER reset_pid().
        if disable_defa:
            self.disable_defa()

    def _send_json(self, payload: dict, wait: float = 0.5, retries: int = 2):
        """
        Send JSON command to robot with a few retry attempts on failure.
        Returns True if successful, False if all retries failed.
        """
        js = json.dumps(payload)
        url = self.base_url + urllib.parse.quote(js)
        attempt = 0
        while True:
            attempt += 1
            try:
                print(f"[ROBOT] Sending JSON to {self.ip} (attempt {attempt}): {payload}")
                resp = requests.get(url, timeout=5)
                print(f"[ROBOT] HTTP {resp.status_code}, response: {resp.text}")
                # small delay so motions have time to start/settle
                time.sleep(wait)
                return True  # success
            except requests.RequestException as exc:
                error_msg = str(exc)
                print(f"[ROBOT] HTTP request failed on attempt {attempt}: {error_msg}")
                # Check if it's a connection error (host down, timeout, etc.)
                if "Host is down" in error_msg or "Connection" in error_msg or "timeout" in error_msg.lower():
                    print("[ROBOT] Connection issue detected. Check robot WiFi connection.")
                if attempt > retries:
                    print("[ROBOT] Giving up after retries. Command may not have been executed.")
                    return False
                # short backoff before retrying (longer for connection issues)
                time.sleep(0.5)
    
    def request_json(self, payload: dict, wait: float = 0.1) -> dict | None:
        """
        Send a JSON command and attempt to parse a JSON response body.
        Returns parsed dict on success, otherwise None.
        """
        js = json.dumps(payload)
        url = self.base_url + urllib.parse.quote(js)
        try:
            print(f"[ROBOT] Sending JSON to {self.ip}: {payload}")
            resp = requests.get(url, timeout=5)
            print(f"[ROBOT] HTTP {resp.status_code}, response: {resp.text}")
            time.sleep(wait)
            try:
                return resp.json()
            except Exception:
                return None
        except requests.RequestException as exc:
            print(f"[ROBOT] HTTP request failed: {exc}")
            return None

    def poll_status(self, duration_s: float = 1.0, max_lines: int = 200) -> list[str]:
        """
        Poll for asynchronous status lines from the robot.

        HTTP transport does not provide a streaming status channel, so this is a no-op.
        Serial transport overrides this to read actual lines.
        """
        return []

    def torque_lock(self, enabled: bool, wait: float = 0.1):
        """
        Torque lock control (CMD_TORQUE_CTRL):
            {"T":210,"cmd":1} -> lock ON
            {"T":210,"cmd":0} -> lock OFF
        See Waveshare docs.
        """
        cmd = {"T": 210, "cmd": 1 if enabled else 0}
        state = "ON" if enabled else "OFF"
        print(f"[ROBOT] Setting torque lock {state} (T=210)")
        self._send_json(cmd, wait=wait)

    def get_feedback(self) -> dict | None:
        """
        Get servo/joint/voltage feedback (CMD_SERVO_RAD_FEEDBACK).
        Returns dict like {"T":1051,...} or None if unavailable.
        """
        return self.request_json({"T": 105})

    def recover_servos(self):
        """
        Best-effort recovery sequence after servo failures.
        This cannot fix hardware faults, but can restore control after firmware hiccups.
        """
        print("[ROBOT] Attempting recovery: torque lock ON, reset PID, disable DEFA")
        try:
            self.torque_lock(True, wait=0.2)
        except Exception:
            pass
        try:
            self.reset_pid(wait=0.2)
        except Exception:
            pass
        try:
            self.disable_defa()
        except Exception:
            pass

    def disable_defa(self):
        """
        Disable DEFA (Dynamic External Force Adaptation).
        
        When DEFA is enabled, the robot automatically returns to its original
        position after external forces (or programmatic movements), which can
        cause unwanted behavior. This method disables DEFA to allow normal control.
        
        Uses T=112 command with mode=0 to disable DEFA.
        """
        cmd = {
            "T": 112,  # DEFA control command
            "mode": 0,  # 0 = disable DEFA
            "b": 1000,  # Base joint torque limit (1000 = disabled)
            "s": 1000,  # Shoulder joint torque limit (1000 = disabled)
            "e": 1000,  # Elbow joint torque limit (1000 = disabled)
            "h": 1000,  # Hand joint torque limit (1000 = disabled)
        }
        print("[ROBOT] Disabling DEFA (Dynamic External Force Adaptation)...")
        self._send_json(cmd, wait=0.3)
        print("[ROBOT] DEFA disabled. Robot will no longer auto-return to original position.")
    
    def enable_defa(self):
        """
        Enable DEFA (Dynamic External Force Adaptation).
        
        When enabled, the robot will automatically return to its original position
        if moved by external forces. This is useful for safety/compliance but
        interferes with programmatic control.
        """
        cmd = {
            "T": 112,  # DEFA control command
            "mode": 1,  # 1 = enable DEFA
            "b": 1000,
            "s": 1000,
            "e": 1000,
            "h": 1000,
        }
        print("[ROBOT] Enabling DEFA (Dynamic External Force Adaptation)...")
        self._send_json(cmd, wait=0.3)
        print("[ROBOT] DEFA enabled.")

    def move_abs_xyz(self, x: float, y: float, z: float, t: float | None = None,
                     wait: float = 0.3):
        """
        Move to absolute position. Returns False if robot is disabled.
        """
        if not self._enabled:
            print("[ROBOT] Movement command ignored - robot is disabled")
            return False
        
        # Clamp absolute targets to workspace limits (if enabled)
        if WORKSPACE_LIMITS is not None:
            x_min, x_max = WORKSPACE_LIMITS["x"]
            y_min, y_max = WORKSPACE_LIMITS["y"]
            z_min, z_max = WORKSPACE_LIMITS["z"]
            x_raw, y_raw, z_raw = x, y, z
            x = max(x_min, min(x_max, x))
            y = max(y_min, min(y_max, y))
            z = max(z_min, min(z_max, z))
            if (x, y, z) != (x_raw, y_raw, z_raw):
                print(
                    f"[ROBOT] Workspace clamp applied: "
                    f"({x_raw:.1f},{y_raw:.1f},{z_raw:.1f}) -> ({x:.1f},{y:.1f},{z:.1f}). "
                    "Adjust WORKSPACE_LIMITS if needed."
                )
        
        if t is None:
            t = self.t
        
        cmd = {
            "T": 1041,  # CMD_XYZT_DIRECT_CTRL: move EoAT to (x,y,z,t).[web:10][web:20]
            "x": int(x),
            "y": int(y),
            "z": int(z),
            "t": float(t),
        }
        success = self._send_json(cmd, wait=wait)
        # Only update position tracking if command succeeded
        if success:
            self.x, self.y, self.z, self.t = x, y, z, t
            self._has_moved = True
        return success

    def move_rel(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0,
                 dt: float = 0.0, wait: float = 0.3):
        """
        Move the end-effector by a delta in Cartesian space, clamped to a
        conservative reachable workspace.
        
        WARNING: If we haven't tracked the robot's position yet (first move),
        we initialize to a safe default position. This may cause an unexpected
        jump if the robot is already in a different position.
        """
        # If this is the first move, initialize to a safe default position
        # This prevents errors, but the robot may jump to this position
        if not self._has_moved:
            if WORKSPACE_LIMITS is not None:
                self.x = (WORKSPACE_LIMITS["x"][0] + WORKSPACE_LIMITS["x"][1]) / 2
                self.y = (WORKSPACE_LIMITS["y"][0] + WORKSPACE_LIMITS["y"][1]) / 2
                self.z = (WORKSPACE_LIMITS["z"][0] + WORKSPACE_LIMITS["z"][1]) / 2
            else:
                self.x, self.y, self.z = DEFAULT_INIT_POSE
            print(
                f"[ROBOT] WARNING: First relative move detected. "
                f"Initializing to safe default position (x={self.x:.1f}, y={self.y:.1f}, z={self.z:.1f}, t={self.t:.2f}). "
                "The robot may jump to this position if it's currently elsewhere."
            )
        
        # Apply deltas
        x = self.x + dx
        y = self.y + dy
        z = self.z + dz
        # For relative moves, preserve current clamp angle (don't change t unless dt is specified)
        t = self.t + dt

        # Clamp to workspace limits (skip if WORKSPACE_LIMITS is None)
        if WORKSPACE_LIMITS is not None:
            x_min, x_max = WORKSPACE_LIMITS["x"]
            y_min, y_max = WORKSPACE_LIMITS["y"]
            z_min, z_max = WORKSPACE_LIMITS["z"]
            x_raw, y_raw, z_raw = x, y, z
            x = max(x_min, min(x_max, x))
            y = max(y_min, min(y_max, y))
            z = max(z_min, min(z_max, z))
            # Warn when a limit is hit so user knows why the robot didn't move further
            if x != x_raw or y != y_raw or z != z_raw:
                limits_hit = []
                if x == x_min or x == x_max:
                    limits_hit.append(f"x={x}")
                if y == y_min or y == y_max:
                    limits_hit.append(f"y={y}")
                if z == z_min or z == z_max:
                    limits_hit.append(f"z={z}")
                print(f"[ROBOT] Workspace limit reached ({', '.join(limits_hit)}). Say 'init' to re-center.")

        print(f"[ROBOT] move_rel -> target: x={x}, y={y}, z={z}, t={t}")
        self.move_abs_xyz(x, y, z, t, wait=wait)

    def open_gripper(self, wait: float = 0.8):
        """
        Open the clamp / gripper using EOAT hand control (T=106).

        We send a smaller wrist angle (around 1.2 rad) within the documented
        1.08–3.14 rad range so the clamp opens.
        """
        angle = float(EOAT_OPEN_ANGLE)
        cmd = {
            "T": 106,     # CMD_EOAT_HAND_CTRL
            "cmd": angle
        }
        print(f"[ROBOT] Opening gripper to angle {angle} rad via EOAT command")
        self._send_json(cmd, wait=wait)
        # Keep t in sync so subsequent XYZ+T moves reuse this wrist angle
        self.t = angle

    def close_gripper(self, wait: float = 0.8):
        """
        Close the clamp / gripper using EOAT hand control (T=106).

        We send an angle near 3.14 rad so the clamp fully closes.
        """
        angle = float(EOAT_CLOSE_ANGLE)
        cmd = {
            "T": 106,     # CMD_EOAT_HAND_CTRL
            "cmd": angle
        }
        print(f"[ROBOT] Closing gripper to angle {angle} rad via EOAT command")
        self._send_json(cmd, wait=wait)
        self.t = angle

    # ------------------------------------------------------------------
    # LED / light control
    # ------------------------------------------------------------------

    def led_on(self, wait: float = 0.1):
        """
        Turn the on-board LED light ON using T=114.
        """
        cmd = {
            "T": 114,
            "led": 255,  # 255 = fully on (per official examples)
        }
        print("[ROBOT] Turning LED ON")
        self._send_json(cmd, wait=wait)

    def led_off(self, wait: float = 0.1):
        """
        Turn the on-board LED light OFF using T=114.
        """
        cmd = {
            "T": 114,
            "led": 0,  # 0 = off
        }
        print("[ROBOT] Turning LED OFF")
        self._send_json(cmd, wait=wait)

    # ------------------------------------------------------------------
    # High-level helper commands
    # ------------------------------------------------------------------

    def reset_pid(self, wait: float = 0.1):
        """
        Reset PID of all joints to factory default values.

        Uses CMD_RESET_PID:
            {"T": 109}
        """
        cmd = {"T": 109}
        print("[ROBOT] Resetting joint PID to defaults (CMD_RESET_PID)")
        self._send_json(cmd, wait=wait)
    # ------------------------------------------------------------------
    # High-level helper commands
    # ------------------------------------------------------------------

    def init_pose(self, wait: float = 1.0):
        """
        Move robot to a known safe initial pose (workspace center, or DEFAULT_INIT_POSE if limits disabled).
        """
        if WORKSPACE_LIMITS is not None:
            x = (WORKSPACE_LIMITS["x"][0] + WORKSPACE_LIMITS["x"][1]) / 2
            y = 0.0
            z = (WORKSPACE_LIMITS["z"][0] + WORKSPACE_LIMITS["z"][1]) / 2
        else:
            x, y, z = DEFAULT_INIT_POSE
        t = EOAT_CLOSE_ANGLE
        print(
            f"[ROBOT] Initializing pose to "
            f"x={x:.1f}, y={y:.1f}, z={z:.1f}, t={t:.2f}"
        )
        self.move_abs_xyz(x, y, z, t, wait=wait)
        # Reset base joint angle tracking
        self.base_angle = 0.0

    def cmd_move_left(self, steps: float = 1.0):
        """Move base left: negative Y."""
        if not self._enabled:
            print("[ROBOT] Command ignored - robot is disabled")
            return
        distance = STEP_XY * steps
        print(f"[ROBOT] Command: move left ({steps:.1f} steps = {distance:.1f}mm)")
        self.move_rel(dy=-distance)

    def cmd_move_right(self, steps: float = 1.0):
        """Move base right: positive Y."""
        if not self._enabled:
            print("[ROBOT] Command ignored - robot is disabled")
            return
        distance = STEP_XY * steps
        print(f"[ROBOT] Command: move right ({steps:.1f} steps = {distance:.1f}mm)")
        self.move_rel(dy=distance)

    def cmd_move_up(self, steps: float = 1.0):
        """Move end-effector up: positive Z."""
        if not self._enabled:
            print("[ROBOT] Command ignored - robot is disabled")
            return
        distance = STEP_Z * steps
        print(f"[ROBOT] Command: move up ({steps:.1f} steps = {distance:.1f}mm)")
        self.move_rel(dz=distance)

    def cmd_move_down(self, steps: float = 1.0):
        """Move end-effector down: negative Z."""
        if not self._enabled:
            print("[ROBOT] Command ignored - robot is disabled")
            return
        distance = STEP_Z * steps
        print(f"[ROBOT] Command: move down ({steps:.1f} steps = {distance:.1f}mm)")
        self.move_rel(dz=-distance)

    def cmd_forward(self, steps: float = 1.0):
        """Move end-effector forward: positive X."""
        if not self._enabled:
            print("[ROBOT] Command ignored - robot is disabled")
            return
        distance = STEP_XY * steps
        print(f"[ROBOT] Command: move forward ({steps:.1f} steps = {distance:.1f}mm)")
        self.move_rel(dx=distance)

    def cmd_backward(self, steps: float = 1.0):
        """Move end-effector backward: negative X."""
        if not self._enabled:
            print("[ROBOT] Command ignored - robot is disabled")
            return
        distance = STEP_XY * steps
        print(f"[ROBOT] Command: move backward ({steps:.1f} steps = {distance:.1f}mm)")
        self.move_rel(dx=-distance)

    def cmd_rotate_cw(self, steps: float = 1.0):
        """
        Rotate base clockwise (right) using single-joint control.

        Uses CMD_SINGLE_JOINT_CTRL in radians (T = 101) on joint 1 (base).
        Angle decreases → base turns right.
        """
        if not self._enabled:
            print("[ROBOT] Command ignored - robot is disabled")
            return
        # Decrease base angle and clamp to limits
        rotation = STEP_ROT * steps
        self.base_angle -= rotation
        self.base_angle = max(BASE_ANGLE_LIMITS[0], min(BASE_ANGLE_LIMITS[1], self.base_angle))
        cmd = {
            "T": 101,          # CMD_SINGLE_JOINT_CTRL (radians)
            "joint": 1,        # base joint
            "rad": float(self.base_angle),
        }
        print(f"[ROBOT] Command: rotate base clockwise ({steps:.1f} steps = {rotation:.3f} rad) to {self.base_angle:.3f} rad")
        self._send_json(cmd, wait=0.3)

    def cmd_rotate_ccw(self, steps: float = 1.0):
        """
        Rotate base counter-clockwise (left) using single-joint control.

        Uses CMD_SINGLE_JOINT_CTRL in radians (T = 101) on joint 1 (base).
        Angle increases → base turns left.
        """
        if not self._enabled:
            print("[ROBOT] Command ignored - robot is disabled")
            return
        # Increase base angle and clamp to limits
        rotation = STEP_ROT * steps
        self.base_angle += rotation
        self.base_angle = max(BASE_ANGLE_LIMITS[0], min(BASE_ANGLE_LIMITS[1], self.base_angle))
        cmd = {
            "T": 101,          # CMD_SINGLE_JOINT_CTRL (radians)
            "joint": 1,        # base joint
            "rad": float(self.base_angle),
        }
        print(f"[ROBOT] Command: rotate base counter-clockwise ({steps:.1f} steps = {rotation:.3f} rad) to {self.base_angle:.3f} rad")
        self._send_json(cmd, wait=0.3)
