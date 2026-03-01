"""
Voice-controlled demo for Waveshare RoArm-M2-S.

Usage (from repo root):
    1. Install dependencies:
           pip install -r requirements.txt
    2. Set configuration below:
           - ROBOT_IP:       IP address of the RoArm-M2-S (AP or LAN mode)
           - VOSK_MODEL_PATH: path to an unpacked Vosk offline model directory
             (e.g. 'vosk-model-small-en-us-0.15')
    3. Run the demo:
           python main.py

Example voice commands:
    - \"move left\", \"go left\"
    - \"move right\", \"go right\"
    - \"move up\", \"go up\"
    - \"move down\", \"go down\"
    - \"move forward\", \"go forward\"
    - \"move back\", \"go back\"
    - \"open\", \"close\"
    - \"rotate left\", \"rotate right\"
    - \"stop\"
    - \"init\" / \"initialize\" / \"initialize robot\" / \"come back to original position\" (move to safe start pose)
    - \"light on\" / \"lights on\" / \"light off\" / \"lights off\" (LED control)
    
    You can also specify steps to reduce how many commands you need:
    - \"go up by 5 steps\"
    - \"rotate left by 10 steps\"
    - \"move right 2 steps\"
"""

import subprocess
import sys
import time

from camera_view import CameraBroadcaster
from roarm_http import RoArmHTTP
from roarm_serial import RoArmSerial
from voice import VoiceCommandListener


# CONFIG – change these to your environment
ROBOT_IP = "192.168.4.1"  # use the actual IP of your RoArm-M2-S (for WiFi/HTTP)
VOSK_MODEL_PATH = "vosk-model-small-en-us-0.15"

# Recommended: disable DEFA so robot doesn't auto-return after moves
DISABLE_DEFA = True

# Voice safety: ignore recognition right after listener starts (prevents noise triggering motion)
VOICE_ARM_DELAY_S = 4.0
# Optional: require a prefix word to reduce false triggers (e.g. "robot move left")
VOICE_PREFIX: str | None = None  # e.g. "robot"

# Voice backend selection: "vosk" or "whisper"
VOICE_BACKEND = "whisper"
# Whisper config (used only when VOICE_BACKEND="whisper")
WHISPER_MODEL = "small.en"
WHISPER_LANGUAGE = "en"

# Transport selection: "wifi" (HTTP) or "serial"
TRANSPORT = "serial"  # "wifi" or "serial"
SERIAL_PORT = "/dev/tty.usbserial-1430"  # adjust to your system (e.g. COM20 on Windows)


SUPPORTED_COMMANDS = {
    "move left": "MOVE_LEFT",
    "go left": "MOVE_LEFT",
    "move right": "MOVE_RIGHT",
    "go right": "MOVE_RIGHT",
    "move up": "MOVE_UP",
    "go up": "MOVE_UP",
    "move down": "MOVE_DOWN",
    "go down": "MOVE_DOWN",
    "move forward": "FORWARD",
    "go forward": "FORWARD",
    "move back": "BACKWARD",
    "go back": "BACKWARD",
    # Gripper control – keep legacy phrases but prefer simple \"open\" / \"close\"
    "open": "OPEN_GRIPPER",
    "close": "CLOSE_GRIPPER",
    "open gripper": "OPEN_GRIPPER",
    "open clamp": "OPEN_GRIPPER",
    "close gripper": "CLOSE_GRIPPER",
    "close clamp": "CLOSE_GRIPPER",
    "rotate left": "ROTATE_CCW",
    "rotate right": "ROTATE_CW",
    # Light / LED control
    "light on": "LED_ON",
    "turn on the light": "LED_ON",
    "turn the light on": "LED_ON",
    "led on": "LED_ON",
    "light off": "LED_OFF",
    "turn off the light": "LED_OFF",
    "turn the light off": "LED_OFF",
    "led off": "LED_OFF",
    "lights on": "LED_ON",
    "lights off": "LED_OFF",
    "turn on the lights": "LED_ON",
    "turn off the lights": "LED_OFF",
    "turn the lights on": "LED_ON",
    "turn the lights off": "LED_OFF",
    "stop": "STOP",
    "emergency stop": "EMERGENCY_STOP",
    "enable": "ENABLE",
    "disable": "DISABLE",
    "init": "INIT",
    "initialize": "INIT",
    "initialize robot": "INIT",
    "come back to original position": "INIT",
    "come back to init": "INIT",
    "return to original position": "INIT",
    "go to original position": "INIT",
    "original position": "INIT",
}

# Optional Whisper bias prompt (helps accuracy for command phrases)
WHISPER_INITIAL_PROMPT = (
    "Commands: " + ", ".join(sorted(SUPPORTED_COMMANDS.keys())) + "."
)


def parse_direction_command(text: str):
    """
    Map recognized text to an internal command ID and optional step count.
    
    Returns: (command_id, steps) tuple, or (None, None) if command not recognized.
    Steps defaults to 1.0 if not specified in the text.
    
    Examples:
        "move left" -> ("MOVE_LEFT", 1.0)
        "rotate left by 10 steps" -> ("ROTATE_CCW", 10.0)
        "move right 5 steps" -> ("MOVE_RIGHT", 5.0)
        "go up by five steps" -> ("MOVE_UP", 5.0)
    """
    import re
    
    t = text.lower().strip()
    
    # Try to extract a number from the text (look for patterns like "10 steps",
    # "by 5", or word numbers like "five steps").
    steps = 1.0  # default

    number_words = {
        "one": 1.0,
        "two": 2.0,
        "three": 3.0,
        "four": 4.0,
        "five": 5.0,
        "six": 6.0,
        "seven": 7.0,
        "eight": 8.0,
        "nine": 9.0,
        "ten": 10.0,
    }

    step_patterns = [
        r'(\d+(?:\.\d+)?)\s+steps?',            # "10 steps" or "5 step"
        r'by\s+(\d+(?:\.\d+)?)',                # "by 10"
        r'(\d+(?:\.\d+)?)\s+times?',            # "10 times"
        r'\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+steps?',   # "five steps"
        r'by\s+(one|two|three|four|five|six|seven|eight|nine|ten)',         # "by five"
        r'\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+times?',   # "five times"
    ]
    for pattern in step_patterns:
        match = re.search(pattern, t)
        if match:
            try:
                token = match.group(1)
                if token in number_words:
                    steps = number_words[token]
                else:
                    steps = float(token)
                # Remove the step number from text for command matching
                t = re.sub(pattern, '', t).strip()
                break
            except ValueError:
                pass
    
    # First, try exact matches for common commands
    exact_phrases = {
        "move left": "MOVE_LEFT",
        "go left": "MOVE_LEFT",
        "move right": "MOVE_RIGHT",
        "go right": "MOVE_RIGHT",
        "move up": "MOVE_UP",
        "go up": "MOVE_UP",
        "move down": "MOVE_DOWN",
        "go down": "MOVE_DOWN",
        "move forward": "FORWARD",
        "go forward": "FORWARD",
        "move back": "BACKWARD",
        "go back": "BACKWARD",
        "open": "OPEN_GRIPPER",
        "close": "CLOSE_GRIPPER",
        "open gripper": "OPEN_GRIPPER",
        "open clamp": "OPEN_GRIPPER",
        "close gripper": "CLOSE_GRIPPER",
        "close clamp": "CLOSE_GRIPPER",
        "rotate left": "ROTATE_CCW",
        "rotate right": "ROTATE_CW",
        "light on": "LED_ON",
        "light off": "LED_OFF",
        "lights on": "LED_ON",
        "lights off": "LED_OFF",
        "init": "INIT",
        "initialize": "INIT",
        "initialize robot": "INIT",
        "come back to original position": "INIT",
        "come back to init": "INIT",
        "return to original position": "INIT",
        "go to original position": "INIT",
        "original position": "INIT",
        "stop": "STOP",
    }
    
    # Check exact match first
    if t in exact_phrases:
        return (exact_phrases[t], steps)
    
    # Then check if any phrase appears as a whole word/phrase
    words = t.split()
    for phrase, cmd in SUPPORTED_COMMANDS.items():
        phrase_words = phrase.split()
        # Check if all words of the phrase appear consecutively in the text
        if len(phrase_words) <= len(words):
            for i in range(len(words) - len(phrase_words) + 1):
                if words[i:i + len(phrase_words)] == phrase_words:
                    return (cmd, steps)
    
    return (None, None)


def speak(text: str):
    """
    macOS TTS: uses 'say', which is offline and simple.
    Replace with another TTS engine if needed.
    """
    try:
        subprocess.run(["say", text], check=False)
    except FileNotFoundError:
        print("[TTS] say command not available, text:", text)


class VoiceControlledDemo:
    def __init__(self):
        print(f"[SYSTEM] Initialising demo. ROBOT_IP={ROBOT_IP}, VOSK_MODEL_PATH={VOSK_MODEL_PATH}")

        if TRANSPORT.lower() == "serial":
            print(f"[SYSTEM] Using SERIAL transport on port {SERIAL_PORT}")
            self.robot = RoArmSerial(SERIAL_PORT, disable_defa=DISABLE_DEFA)
        else:
            print(f"[SYSTEM] Using HTTP transport to {ROBOT_IP}")
            self.robot = RoArmHTTP(ROBOT_IP, disable_defa=DISABLE_DEFA)

        # Move robot to a known safe initial pose once at startup
        try:
            print("[SYSTEM] Moving robot to initial pose...")
            self.robot.init_pose()
        except Exception as exc:
            print(f"[SYSTEM] Failed to initialize pose: {exc}")

        if VOICE_BACKEND.lower().strip() == "whisper":
            self.voice_listener = VoiceCommandListener(
                backend="whisper",
                whisper_model=WHISPER_MODEL,
                language=WHISPER_LANGUAGE,
                initial_prompt=WHISPER_INITIAL_PROMPT,
                # segmentation defaults (tuned for command phrases)
                silence_end_s=1.0,
                pre_roll_s=0.25,
            )
        else:
            self.voice_listener = VoiceCommandListener(
                backend="vosk",
                model_path=VOSK_MODEL_PATH,
            )
        self.camera = CameraBroadcaster(camera_index=0)
        self._speaking = False  # Flag to prevent voice feedback loop
        self._last_command_time = 0.0  # For debouncing commands
        self._command_cooldown = 2.0  # Seconds between commands
        self._busy = False  # Robot is executing a command
        self._voice_armed_at = 0.0  # time.time() when voice commands become active
        self._last_fault_spoken_at = 0.0

    def handle_command(self, cmd: str, steps: float = 1.0):
        """
        Execute a robot command with optional step count.
        
        Args:
            cmd: Command ID (e.g., "MOVE_LEFT", "ROTATE_CCW")
            steps: Number of steps to execute (default 1.0)
        """
        print(f"[DEMO] Executing command: {cmd}" + (f" ({steps:.1f} steps)" if steps != 1.0 else ""))

        if cmd == "MOVE_LEFT":
            self.robot.cmd_move_left(steps)
        elif cmd == "MOVE_RIGHT":
            self.robot.cmd_move_right(steps)
        elif cmd == "MOVE_UP":
            self.robot.cmd_move_up(steps)
        elif cmd == "MOVE_DOWN":
            self.robot.cmd_move_down(steps)
        elif cmd == "FORWARD":
            self.robot.cmd_forward(steps)
        elif cmd == "BACKWARD":
            self.robot.cmd_backward(steps)
        elif cmd == "ROTATE_CCW":
            self.robot.cmd_rotate_ccw(steps)
        elif cmd == "ROTATE_CW":
            self.robot.cmd_rotate_cw(steps)
        elif cmd == "OPEN_GRIPPER":
            self.robot.open_gripper()
        elif cmd == "CLOSE_GRIPPER":
            self.robot.close_gripper()
        elif cmd == "LED_ON":
            print("[DEMO] Turning light on")
            self.robot.led_on()
        elif cmd == "LED_OFF":
            print("[DEMO] Turning light off")
            self.robot.led_off()
        elif cmd == "INIT":
            print("[DEMO] Initializing robot pose")
            self.robot.init_pose()
        elif cmd == "STOP":
            # STOP disables the robot to prevent further movement
            print("[DEMO] Stop requested - disabling robot")
            self.robot.disable()
        elif cmd == "EMERGENCY_STOP":
            # Emergency stop immediately disables the robot
            print("[DEMO] EMERGENCY STOP - disabling robot immediately")
            self.robot.emergency_stop()
        elif cmd == "ENABLE":
            print("[DEMO] Enabling robot")
            self.robot.enable()
        elif cmd == "DISABLE":
            print("[DEMO] Disabling robot")
            self.robot.disable()
        else:
            print(f"[DEMO] Unknown command: {cmd}")

        # If transport reports a fault, speak a human warning (rate-limited).
        fault_time = getattr(self.robot, "last_fault_time", None)
        fault_msg = getattr(self.robot, "last_fault_msg", None)
        now = time.time()
        if fault_time and now - self._last_fault_spoken_at > 8.0:
            # Avoid phrases that match command triggers.
            warn = "Robot fault detected. Please check servos and power."
            print(f"[DEMO] Fault detected: {fault_msg}")
            try:
                self._speaking = True
                speak(warn)
                time.sleep(1.0)
            finally:
                self._speaking = False
                self._last_fault_spoken_at = now

    def start(self):
        # Arm voice after a short delay to avoid boot/init noise triggering commands
        self._voice_armed_at = time.time() + float(VOICE_ARM_DELAY_S)

        def on_text(text: str):
            # Skip if we're currently speaking (prevents TTS feedback loop)
            if self._speaking:
                print(f"[VOICE] Ignoring '{text}' (TTS is speaking)")
                return

            # Skip if a previous command is still being executed
            if self._busy:
                print(f"[VOICE] Ignoring '{text}' (robot busy)")
                return
            
            # Debounce: ignore commands too close together
            current_time = time.time()
            if current_time < self._voice_armed_at:
                print(f"[VOICE] Ignoring '{text}' (voice arming delay)")
                return

            if VOICE_PREFIX:
                t = text.strip().lower()
                prefix = VOICE_PREFIX.strip().lower()
                if not (t == prefix or t.startswith(prefix + " ")):
                    print(f"[VOICE] Ignoring '{text}' (missing prefix '{VOICE_PREFIX}')")
                    return
                # Strip prefix before parsing
                text = t[len(prefix):].strip()

            if current_time - self._last_command_time < self._command_cooldown:
                print(f"[VOICE] Ignoring '{text}' (too soon after last command)")
                return
            
            cmd, steps = parse_direction_command(text)
            if cmd:
                step_msg = f" ({steps:.1f} steps)" if steps != 1.0 else ""
                print(f"[VOICE] Heard: '{text}' -> Command: {cmd}{step_msg}")
                self._last_command_time = current_time

                # Mark robot as busy until this command completes
                self._busy = True
                try:
                    ack = self._ack_text(cmd, steps)
                    print(f"[VOICE] Saying: {ack}")
                    
                    # Pause voice recognition during TTS and briefly after, so the mic
                    # doesn't re-trigger on the TTS output (feedback loop).
                    self._speaking = True
                    speak(ack)
                    time.sleep(2.0)  # Ignore recognizer output that echoes TTS
                    self._speaking = False
                    
                    # Execute the robot command (blocking in this thread)
                    self.handle_command(cmd, steps)

                    # Small delay after motion before accepting next command
                    time.sleep(0.3)
                finally:
                    self._busy = False
            else:
                # Command not recognized - log it but don't speak (to avoid feedback loops)
                print(f"[VOICE] Heard: '{text}' -> Command not supported")

        print("[SYSTEM] Starting offline voice listener...")
        self.voice_listener.start(on_text_callback=on_text)
        print("[SYSTEM] Say commands like 'move left', 'go up', 'open gripper'...")
        print("[SYSTEM] Press Ctrl+C in terminal or 'q' in camera window to stop.")

        try:
            # Run the camera loop in the main thread; this will return when
            # 'q' is pressed or when camera.stop() is called.
            self.camera.run()
        except KeyboardInterrupt:
            print("\n[SYSTEM] Keyboard interrupt, shutting down...")
        finally:
            self.shutdown()

    def _ack_text(self, cmd: str, steps: float = 1.0) -> str:
        """Generate acknowledgment text for a command."""
        step_suffix = f" {steps:.0f} steps" if steps != 1.0 and steps == int(steps) else f" {steps:.1f} steps" if steps != 1.0 else ""
        
        if cmd == "MOVE_LEFT":
            return f"Okay, moving left{step_suffix}"
        if cmd == "MOVE_RIGHT":
            return f"Okay, moving right{step_suffix}"
        if cmd == "MOVE_UP":
            return f"Going up{step_suffix}"
        if cmd == "MOVE_DOWN":
            return f"Going down{step_suffix}"
        if cmd == "FORWARD":
            return f"Moving forward{step_suffix}"
        if cmd == "BACKWARD":
            return f"Moving back{step_suffix}"
        if cmd == "OPEN_GRIPPER":
            return "Opening gripper"
        if cmd == "CLOSE_GRIPPER":
            return "Closing gripper"
        if cmd == "LED_ON":
            # Must not contain "light(s) on" or "led on" etc. to avoid TTS feedback loop
            return "Okay, lamp on"
        if cmd == "LED_OFF":
            return "Okay, lamp off"
        if cmd == "INIT":
            # Phrase must not match any INIT trigger (e.g. "original position") to avoid TTS feedback loop
            return "Okay, moving to start pose"
        if cmd == "ROTATE_CCW":
            return f"Rotating left{step_suffix}"
        if cmd == "ROTATE_CW":
            return f"Rotating right{step_suffix}"
        if cmd == "STOP":
            return "Stopping"
        if cmd == "EMERGENCY_STOP":
            return "Emergency stop"
        if cmd == "ENABLE":
            return "Robot enabled"
        if cmd == "DISABLE":
            return "Robot disabled"
        return "Command received"

    def shutdown(self):
        print("[SYSTEM] Stopping voice listener and camera...")
        self.voice_listener.stop()
        self.camera.stop()


if __name__ == "__main__":
    demo = VoiceControlledDemo()
    demo.start()
    sys.exit(0)
