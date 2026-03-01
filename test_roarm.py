"""
Test script for RoArm-M2-S robot control (without voice/camera).

This script allows you to test robot movements and gripper control
directly without needing voice recognition.

NOTE: The script automatically disables DEFA (Dynamic External Force
Adaptation) on startup. DEFA causes the robot to return to its original
position after movements, which interferes with programmatic control.

Usage:
    python test_roarm.py

Commands:
    - l / left     : Move left
    - r / right    : Move right
    - u / up       : Move up
    - d / down     : Move down
    - f / forward  : Move forward
    - b / back     : Move backward
    - rotl         : Rotate left (counter-clockwise)
    - rotr         : Rotate right (clockwise)
    - open         : Open gripper
    - close        : Close gripper
    - ledon        : Turn LED/light on
    - ledoff       : Turn LED/light off
    - init         : Move robot to safe initial pose
    - health [SEC] : Poll servo status lines for SEC seconds (default 2.0)
    - feedback     : Query joint/voltage feedback (T=105, if supported)
    - stop         : Stop (no-op, just prints message)
    - status       : Show current position tracking
    - quit / exit  : Exit the test
"""

import sys
import re
from roarm_http import RoArmHTTP
from roarm_serial import RoArmSerial

# CONFIG - connection settings
ROBOT_IP = "192.168.4.1"  # Use the actual IP of your RoArm-M2-S (for WiFi/HTTP)
USE_SERIAL = True         # True to use serial, False to use HTTP
SERIAL_PORT = "/dev/tty.usbserial-1430"  # Adjust to your system (e.g. COM20 on Windows)


def print_help():
    """Print available commands."""
    print("\nAvailable commands:")
    print("  l / left [N]     - Move left (N steps, default 1)")
    print("  r / right [N]    - Move right (N steps, default 1)")
    print("  u / up [N]       - Move up (N steps, default 1)")
    print("  d / down [N]     - Move down (N steps, default 1)")
    print("  f / forward [N]  - Move forward (N steps, default 1)")
    print("  b / back [N]     - Move backward (N steps, default 1)")
    print("  rotl [N]         - Rotate left (N steps, default 1)")
    print("  rotr [N]         - Rotate right (N steps, default 1)")
    print("  open             - Open gripper")
    print("  close            - Close gripper")
    print("  health [SEC]      - Poll servo/status lines for SEC seconds (default 2.0)")
    print("  feedback          - Query servo/joint/voltage feedback (T=105)")
    print("  stop             - Stop (no-op)")
    print("  status           - Show current position tracking")
    print("  help             - Show this help message")
    print("  quit / exit      - Exit the test")
    print("\nStep sizes:")
    print(f"  - XY movements (left/right/forward/back): 40mm per step")
    print(f"  - Z movements (up/down): 40mm per step")
    print(f"  - Rotation: 0.5 rad (~28.6°) per step")
    print("\nExamples:")
    print("  'r'     - Move right 1 step (40mm)")
    print("  'r 5'   - Move right 5 steps (200mm)")
    print("  'f 2.5' - Move forward 2.5 steps (100mm)")
    print("  'rotl 3' - Rotate left 3 steps (~85.8°)")
    print()


def show_status(robot: RoArmHTTP):
    """Show the robot's tracked position."""
    if robot._has_moved:
        print(f"[STATUS] Tracked position: x={robot.x}, y={robot.y}, z={robot.z}, t={robot.t}")
    else:
        print("[STATUS] No moves yet - position not initialized")
    print(f"[STATUS] Has moved: {robot._has_moved}")


def main():
    """Main test loop."""
    print("=" * 60)
    print("RoArm-M2-S Test Script")
    print("=" * 60)
    transport = "SERIAL" if USE_SERIAL else "HTTP"
    print(f"Transport: {transport}")
    print(f"  - HTTP IP    : {ROBOT_IP}")
    print(f"  - Serial port: {SERIAL_PORT}")
    print("Type 'help' for available commands, or 'quit' to exit")
    print()

    try:
        if USE_SERIAL:
            print(f"[TEST] Using SERIAL transport on {SERIAL_PORT}")
            robot = RoArmSerial(SERIAL_PORT, disable_defa=True)
        else:
            print(f"[TEST] Using HTTP transport to {ROBOT_IP}")
            robot = RoArmHTTP(ROBOT_IP, disable_defa=True)

        print("[TEST] Connected to robot (initialization complete)")
        print("[TEST] Note: First move will initialize position tracking")
        print()

        while True:
            try:
                command = input("Command> ").strip().lower()

                if not command:
                    continue

                # Parse command and optional number
                parts = command.split()
                cmd = parts[0]
                steps = 1.0
                if len(parts) > 1:
                    try:
                        steps = float(parts[1])
                    except ValueError:
                        steps = 1.0

                if cmd in ["quit", "exit", "q"]:
                    print("[TEST] Exiting...")
                    break

                elif cmd in ["help", "h", "?"]:
                    print_help()

                elif cmd in ["l", "left"]:
                    print(f"[TEST] Moving left {steps:.1f} step(s)...")
                    robot.cmd_move_left(steps)

                elif cmd in ["r", "right"]:
                    print(f"[TEST] Moving right {steps:.1f} step(s)...")
                    robot.cmd_move_right(steps)

                elif cmd in ["u", "up"]:
                    print(f"[TEST] Moving up {steps:.1f} step(s)...")
                    robot.cmd_move_up(steps)

                elif cmd in ["d", "down"]:
                    print(f"[TEST] Moving down {steps:.1f} step(s)...")
                    robot.cmd_move_down(steps)

                elif cmd in ["f", "forward"]:
                    print(f"[TEST] Moving forward {steps:.1f} step(s)...")
                    robot.cmd_forward(steps)

                elif cmd in ["b", "back", "backward"]:
                    print(f"[TEST] Moving backward {steps:.1f} step(s)...")
                    robot.cmd_backward(steps)

                elif cmd == "rotl":
                    print(f"[TEST] Rotating left (counter-clockwise) {steps:.1f} step(s)...")
                    robot.cmd_rotate_ccw(steps)

                elif cmd == "rotr":
                    print(f"[TEST] Rotating right (clockwise) {steps:.1f} step(s)...")
                    robot.cmd_rotate_cw(steps)

                elif command == "open":
                    print("[TEST] Opening gripper...")
                    robot.open_gripper()

                elif command == "close":
                    print("[TEST] Closing gripper...")
                    robot.close_gripper()

                elif command == "ledon":
                    print("[TEST] Turning LED ON...")
                    robot.led_on()

                elif command == "ledoff":
                    print("[TEST] Turning LED OFF...")
                    robot.led_off()

                elif command == "init":
                    print("[TEST] Moving robot to initial pose...")
                    robot.init_pose()

                elif cmd in ["health", "check"]:
                    duration = 2.0
                    if len(parts) > 1:
                        try:
                            duration = float(parts[1])
                        except ValueError:
                            duration = 2.0

                    print(f"[TEST] Polling status for {duration:.1f}s...")
                    lines = robot.poll_status(duration_s=duration)
                    if not lines:
                        print("[TEST] No status lines received.")
                        continue

                    failed_ids: set[int] = set()
                    for line in lines:
                        m = re.search(
                            r"servo\s*id\s*:?\s*(\d+).*status\s*:\s*failed",
                            line,
                            re.IGNORECASE,
                        )
                        if m:
                            failed_ids.add(int(m.group(1)))

                    print("[TEST] Status lines:")
                    for line in lines:
                        print(f"  {line}")
                    if failed_ids:
                        print(f"[TEST] Servo failures detected: {sorted(failed_ids)}")
                    else:
                        print("[TEST] No servo failures detected in this window.")

                elif cmd in ["feedback", "fb"]:
                    fb = robot.get_feedback()
                    if not fb:
                        print("[TEST] No feedback received (T=105).")
                        continue
                    v = fb.get("v")
                    volts = (float(v) / 100.0) if v is not None else None
                    print("[TEST] Feedback:")
                    if volts is not None:
                        print(f"  voltage: {volts:.2f} V")
                    for k in ["x", "y", "z", "b", "s", "e", "t", "torB", "torS", "torE", "torH", "torswitchB", "torswitchS", "torswitchE", "torswitchH"]:
                        if k in fb:
                            print(f"  {k}: {fb[k]}")

                elif command == "stop":
                    print("[TEST] Stop command (no-op in this implementation)")

                elif command == "status":
                    show_status(robot)

                else:
                    print(f"[TEST] Unknown command: '{command}'")
                    print("Type 'help' for available commands")

            except KeyboardInterrupt:
                print("\n[TEST] Interrupted by user")
                break
            except Exception as e:
                print(f"[TEST] Error: {e}")
                import traceback
                traceback.print_exc()

    except Exception as e:
        print(f"[TEST] Failed to initialize robot: {e}")
        print("[TEST] Make sure:")
        if USE_SERIAL:
            print(f"  1. Serial port is correct and accessible (currently: {SERIAL_PORT})")
            print("  2. Robot is powered on and connected via USB/serial")
        else:
            print("  1. Robot is powered on and connected to WiFi")
            print(f"  2. ROBOT_IP is correct (currently: {ROBOT_IP})")
            print("  3. You can reach the robot's web interface")
        sys.exit(1)

    print("[TEST] Test completed.")


if __name__ == "__main__":
    main()
