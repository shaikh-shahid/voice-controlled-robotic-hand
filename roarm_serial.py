"""
Serial transport for RoArm-M2-S that reuses the same JSON command
format as the HTTP interface, but sends it over a USB/TTL serial port.

This class mirrors the public interface of `RoArmHTTP` so the rest of
the code (voice demo, test script) can switch between HTTP and serial
by changing a config flag.
"""

import json
import threading
import time
from typing import Optional

import serial  # type: ignore[import]

from roarm_http import (
    EOAT_CLOSE_ANGLE,
    RoArmHTTP,
)


class RoArmSerial(RoArmHTTP):
    """
    Serial JSON client for RoArm-M2-S.

    Uses the same JSON command set as the HTTP API, but sends commands
    over a serial port at 115200 baud, line-delimited (`\\n`).
    """

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        disable_defa: bool = False,
        abort_on_servo_failure: bool = True,
        servo_failure_window_s: float = 5.0,
        preflight_feedback: bool = True,
        preflight_feedback_timeout_s: float = 1.0,
    ):
        # Port name (e.g. "/dev/tty.usbserial-XXXX" or "COM20")
        self.port = port
        self.baudrate = baudrate

        # Open serial port
        try:
            self.ser = serial.Serial(
                port,
                baudrate=baudrate,
                dsrdtr=None,
                timeout=1.0,
            )
            # Match demo settings from official docs
            self.ser.setRTS(False)
            self.ser.setDTR(False)
            # Clear any leftover buffered bytes from previous sessions
            try:
                self.ser.reset_input_buffer()
                self.ser.reset_output_buffer()
            except Exception:
                pass
        except Exception as exc:  # pragma: no cover - hardware dependent
            raise RuntimeError(f"[ROBOT] Failed to open serial port {port}: {exc}") from exc

        # For logging only – HTTP methods expect an `ip` attribute
        self.ip = f"serial:{port}"

        # Keep a rough track of current pose (x,y,z,t) for relative moves.
        # IMPORTANT: We don't know the robot's actual starting position, so
        # we initialize to None and only track position after first move.
        # This prevents sending unexpected moves on startup.
        self.x = None
        self.y = None
        self.z = None
        # Initialize t (EOAT clamp angle) to closed position (3.14 rad)
        # This prevents the clamp from opening on first move
        self.t: float = EOAT_CLOSE_ANGLE

        # Flag to track if we've made any moves yet
        self._has_moved = False
        # Track base joint angle (joint 1) in radians
        self.base_angle: float = 0.0

        # Enable/disable state - robot starts enabled
        self._enabled = True

        # Serialize access to the serial port.
        # Use RLock because some helper routines may call into other routines.
        self._lock = threading.RLock()
        self._abort_on_servo_failure = bool(abort_on_servo_failure)
        self._servo_failure_window_s = float(servo_failure_window_s)
        self._last_servo_failure_time: float | None = None
        self._last_servo_failure_ids: set[int] = set()
        self._preflight_feedback = bool(preflight_feedback)
        self._preflight_feedback_timeout_s = float(preflight_feedback_timeout_s)

        # Track last fault for UI/voice feedback
        self.last_fault_time: float | None = None
        self.last_fault_msg: str | None = None

        # Always reset joint PID to defaults on startup to avoid any
        # stale tuning from previous sessions.
        try:
            self.reset_pid()
        except Exception as exc:  # pragma: no cover - defensive
            print(f"[ROBOT] Warning: failed to reset PID over serial: {exc}")

        # Optionally disable DEFA on startup.
        # NOTE: Some firmwares reset DEFA state during PID reset, so we
        # apply DEFA disable AFTER reset_pid().
        if disable_defa:
            self.disable_defa()

    def _send_json(
        self,
        payload: dict,
        wait: float = 0.5,
        retries: int = 2,
        *,
        skip_preflight: bool = False,
        skip_abort: bool = False,
    ) -> bool:
        """
        Send JSON command over serial with a few retry attempts on failure.

        Returns True if successful, False if all retries failed.
        """
        js = json.dumps(payload)
        line = (js + "\n").encode("utf-8")
        attempt = 0

        def _handle_resp_line(resp: str) -> None:
            """
            Handle asynchronous firmware/servo status prints.

            IMPORTANT: Some firmwares print servo fault lines asynchronously,
            which are NOT command echoes but indicate the robot may no longer be
            under stable control.
            """
            if not resp:
                return

            # Surface in logs
            print(f"[ROBOT] Serial response: {resp}")
            # NOTE: We intentionally do NOT disable the robot on servo failures here.
            # These lines are useful for diagnosing electrical/hardware issues.
            low = resp.lower()
            if "status: failed" in low:
                self.last_fault_time = time.time()
                self.last_fault_msg = resp
                self._last_servo_failure_time = time.time()
                # Best-effort extract ID
                try:
                    import re

                    m = re.search(r"servo\s*id\s*:?\s*(\d+)", resp, re.IGNORECASE)
                    if m:
                        self._last_servo_failure_ids.add(int(m.group(1)))
                except Exception:
                    pass

        def _drain_available_lines(max_seconds: float = 0.4) -> None:
            """
            Drain any line-delimited responses currently in the input buffer.
            We use a short time window to catch delayed echoes so they don't
            get "attributed" to the next command.
            """
            end = time.time() + max_seconds
            while time.time() < end:
                try:
                    if getattr(self.ser, "in_waiting", 0) <= 0:
                        # Give the device a tiny chance to emit the echo.
                        time.sleep(0.02)
                        if getattr(self.ser, "in_waiting", 0) <= 0:
                            break
                    resp = self.ser.readline().decode("utf-8", errors="ignore").strip()
                    if resp:
                        _handle_resp_line(resp)
                except Exception:
                    break

        def _parse_json_line(line: str) -> dict | None:
            try:
                obj = json.loads(line)
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None

        def _saw_recent_failures() -> tuple[bool, float, list[int]]:
            if self._last_servo_failure_time is None:
                return (False, 0.0, [])
            age = time.time() - self._last_servo_failure_time
            return (age <= self._servo_failure_window_s, age, sorted(self._last_servo_failure_ids))

        def _preflight_check() -> bool:
            """
            Best-effort "servo health" check before sending a command.

            - If the firmware supports T=105 feedback and it returns, we treat that as
              "controller is alive" and optionally validate torque-lock switches.
            - If feedback cannot be obtained, we abort (when enabled) to avoid sending
              commands into an unknown fault state.
            """
            if not self._preflight_feedback:
                return True

            fb = self.request_json(
                {"T": 105},
                expect_t=1051,
                timeout_s=self._preflight_feedback_timeout_s,
            )
            if not fb:
                self.last_fault_time = time.time()
                self.last_fault_msg = "No feedback received (T=105)"
                print(f"[ROBOT] ABORT: No feedback received (T=105). Not sending command: {payload}")
                return False

            # If torque switch flags are present, ensure torque lock is ON.
            tors = [
                fb.get("torswitchB"),
                fb.get("torswitchS"),
                fb.get("torswitchE"),
                fb.get("torswitchH"),
            ]
            if any(v == 0 for v in tors if v is not None):
                print("[ROBOT] Torque switch indicates unlock; enabling torque lock (T=210)")
                try:
                    # Avoid recursive preflight by using raw send.
                    self._send_json({"T": 210, "cmd": 1}, wait=0.2, skip_preflight=True, skip_abort=True)
                except Exception:
                    pass

            # If voltage is present, log when low (do not hard-abort; hardware-dependent).
            v = fb.get("v")
            if v is not None:
                try:
                    volts = float(v) / 100.0
                    if volts < 11.0:
                        print(f"[ROBOT] Warning: low voltage reported: {volts:.2f} V")
                except Exception:
                    pass

            return True

        while True:
            attempt += 1
            try:
                # IMPORTANT: do NOT call request_json()/recover_servos() while holding
                # the serial lock inside this function, otherwise we can deadlock.

                # 0) Drain any pending async status lines first (may update failure flags)
                with self._lock:
                    _drain_available_lines(max_seconds=0.25)

                # 1) Abort/recover based on recent async failure prints
                if (not skip_abort) and self._abort_on_servo_failure:
                    recent, age, ids = _saw_recent_failures()
                    if recent:
                        try:
                            self.recover_servos()
                            # Clear failure window so we can re-check fresh signals.
                            self._last_servo_failure_time = None
                            self._last_servo_failure_ids.clear()
                        except Exception:
                            pass
                        recent2, age2, ids2 = _saw_recent_failures()
                        if recent2:
                            self.last_fault_time = time.time()
                            self.last_fault_msg = f"Servo failure(s) present: {ids2}"
                            print(
                                "[ROBOT] ABORT: Servo failure(s) still present "
                                f"(ids={ids2}). Not sending command: {payload}"
                            )
                            return False

                # 2) Preflight: require a successful T=105 feedback before any command
                if (not skip_preflight) and (not _preflight_check()):
                    return False

                # 3) Send the command and drain echoes under the lock
                with self._lock:
                    _drain_available_lines(max_seconds=0.10)
                    print(
                        f"[ROBOT] Sending JSON over serial {self.port} "
                        f"(attempt {attempt}): {payload}"
                    )
                    self.ser.write(line)
                    try:
                        self.ser.flush()
                    except Exception:
                        pass
                    _drain_available_lines(max_seconds=0.6)

                # small delay so motions have time to start/settle
                time.sleep(wait)
                return True  # success
            except Exception as exc:  # pragma: no cover - hardware dependent
                error_msg = str(exc)
                print(
                    f"[ROBOT] Serial write failed on attempt {attempt}: {error_msg}"
                )
                if attempt > retries:
                    print(
                        "[ROBOT] Giving up after retries. "
                        "Command may not have been executed."
                    )
                    return False
                # short backoff before retrying
                time.sleep(0.5)

    def request_json(self, payload: dict, expect_t: int | None = None, timeout_s: float = 1.0) -> dict | None:
        """
        Send a JSON command and wait for a JSON response line.

        If expect_t is provided, waits for a response with that T value.
        """
        js = json.dumps(payload)
        line = (js + "\n").encode("utf-8")
        end = time.time() + float(timeout_s)

        with self._lock:
            # Drain stale lines first
            try:
                while getattr(self.ser, "in_waiting", 0) > 0:
                    resp = self.ser.readline().decode("utf-8", errors="ignore").strip()
                    if resp:
                        print(f"[ROBOT] Serial response: {resp}")
            except Exception:
                pass

            print(f"[ROBOT] Sending JSON over serial {self.port}: {payload}")
            self.ser.write(line)
            try:
                self.ser.flush()
            except Exception:
                pass

            while time.time() < end:
                try:
                    resp = self.ser.readline().decode("utf-8", errors="ignore").strip()
                except Exception:
                    break
                if not resp:
                    continue
                print(f"[ROBOT] Serial response: {resp}")
                try:
                    obj = json.loads(resp)
                except Exception:
                    # Non-JSON status prints (e.g. Servo ID failed)
                    continue
                if not isinstance(obj, dict):
                    continue
                if expect_t is None or obj.get("T") == expect_t:
                    return obj

        return None

    # ------------------------------------------------------------------
    # Override "service" commands to avoid preflight recursion
    # ------------------------------------------------------------------

    def torque_lock(self, enabled: bool, wait: float = 0.1):
        cmd = {"T": 210, "cmd": 1 if enabled else 0}
        state = "ON" if enabled else "OFF"
        print(f"[ROBOT] Setting torque lock {state} (T=210)")
        return self._send_json(cmd, wait=wait, skip_preflight=True, skip_abort=True)

    def reset_pid(self, wait: float = 0.1):
        cmd = {"T": 109}
        print("[ROBOT] Resetting joint PID to defaults (CMD_RESET_PID)")
        return self._send_json(cmd, wait=wait, skip_preflight=True, skip_abort=True)

    def disable_defa(self):
        cmd = {
            "T": 112,
            "mode": 0,
            "b": 1000,
            "s": 1000,
            "e": 1000,
            "h": 1000,
        }
        print("[ROBOT] Disabling DEFA (Dynamic External Force Adaptation)...")
        ok = self._send_json(cmd, wait=0.3, skip_preflight=True, skip_abort=True)
        if ok:
            print("[ROBOT] DEFA disabled. Robot will no longer auto-return to original position.")
        return ok

    def enable_defa(self):
        cmd = {
            "T": 112,
            "mode": 1,
            "b": 1000,
            "s": 1000,
            "e": 1000,
            "h": 1000,
        }
        print("[ROBOT] Enabling DEFA (Dynamic External Force Adaptation)...")
        ok = self._send_json(cmd, wait=0.3, skip_preflight=True, skip_abort=True)
        if ok:
            print("[ROBOT] DEFA enabled.")
        return ok

    def poll_status(self, duration_s: float = 1.0, max_lines: int = 200) -> list[str]:
        """
        Read asynchronous status lines from the serial port for a short time.

        This is useful to check for lines like:
        - "Servo ID:14 status: failed."
        - "Bytes received: ..."
        """
        lines: list[str] = []
        end = time.time() + float(duration_s)

        with self._lock:
            old_timeout = getattr(self.ser, "timeout", 1.0)
            try:
                # Make reads snappy while we poll.
                try:
                    self.ser.timeout = 0.05
                except Exception:
                    pass

                while time.time() < end and len(lines) < int(max_lines):
                    try:
                        if getattr(self.ser, "in_waiting", 0) <= 0:
                            time.sleep(0.02)
                            continue
                        resp = (
                            self.ser.readline()
                            .decode("utf-8", errors="ignore")
                            .strip()
                        )
                        if resp:
                            lines.append(resp)
                    except Exception:
                        break
            finally:
                try:
                    self.ser.timeout = old_timeout
                except Exception:
                    pass

        return lines

    def get_feedback(self) -> dict | None:
        """
        Get servo/joint/voltage feedback (CMD_SERVO_RAD_FEEDBACK).
        For serial this typically responds with a JSON dict with T=1051.
        """
        return self.request_json({"T": 105}, expect_t=1051, timeout_s=1.5)

    def recover_servos(self):
        """
        Best-effort recovery sequence after servo failures.
        This cannot fix hardware faults, but can restore control after firmware hiccups.
        """
        print("[ROBOT] Attempting recovery: torque lock ON, reset PID, disable DEFA")
        # Use raw commands with skip flags to avoid recursive preflight/recovery loops.
        try:
            self._send_json({"T": 210, "cmd": 1}, wait=0.2, skip_preflight=True, skip_abort=True)
        except Exception:
            pass
        try:
            self._send_json({"T": 109}, wait=0.2, skip_preflight=True, skip_abort=True)
        except Exception:
            pass
        try:
            self._send_json(
                {"T": 112, "mode": 0, "b": 1000, "s": 1000, "e": 1000, "h": 1000},
                wait=0.2,
                skip_preflight=True,
                skip_abort=True,
            )
        except Exception:
            pass

    def close(self) -> None:
        """Close the serial port."""
        try:
            self.ser.close()
            print(f"[ROBOT] Closed serial port {self.port}")
        except Exception:
            pass

