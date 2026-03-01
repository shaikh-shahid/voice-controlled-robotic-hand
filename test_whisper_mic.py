import argparse
import re
import sys
import time

import sounddevice as sd
import numpy as np
import queue
import threading
from collections import deque


def _load_model(model_name: str):
    try:
        import whisper  # type: ignore
    except Exception as exc:
        raise RuntimeError(
            "Whisper is not installed. Install it with:\n"
            "  pip install -U openai-whisper\n"
        ) from exc

    t0 = time.time()
    model = whisper.load_model(model_name)
    dt = time.time() - t0
    print(f"[WHISPER] Loaded model '{model_name}' in {dt:.1f}s")
    return model


def _record_audio(duration_s: float, sample_rate: int, device: int | None):
    frames = int(duration_s * sample_rate)
    print(f"[MIC] Recording {duration_s:.1f}s @ {sample_rate}Hz...")
    audio = sd.rec(
        frames,
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        device=device,
    )
    sd.wait()
    return audio.reshape(-1)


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
    "open": "OPEN_GRIPPER",
    "close": "CLOSE_GRIPPER",
    "open gripper": "OPEN_GRIPPER",
    "open clamp": "OPEN_GRIPPER",
    "close gripper": "CLOSE_GRIPPER",
    "close clamp": "CLOSE_GRIPPER",
    "rotate left": "ROTATE_CCW",
    "rotate right": "ROTATE_CW",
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


def parse_direction_command(text: str):
    """
    Minimal clone of main.py parsing so we can test "will this transcript work?"
    Returns (command_id, steps) or (None, None).
    """
    t = text.lower().strip()

    steps = 1.0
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
        r"(\d+(?:\.\d+)?)\s+steps?",  # "10 steps"
        r"by\s+(\d+(?:\.\d+)?)",  # "by 10"
        r"(\d+(?:\.\d+)?)\s+times?",  # "10 times"
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+steps?",
        r"by\s+(one|two|three|four|five|six|seven|eight|nine|ten)",
        r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+times?",
    ]
    for pattern in step_patterns:
        match = re.search(pattern, t)
        if match:
            token = match.group(1)
            try:
                steps = number_words.get(token, float(token))
                t = re.sub(pattern, "", t).strip()
                break
            except ValueError:
                pass

    # Exact match
    if t in SUPPORTED_COMMANDS:
        return (SUPPORTED_COMMANDS[t], steps)

    # Phrase appears inside longer text (whole words)
    words = t.split()
    for phrase, cmd in SUPPORTED_COMMANDS.items():
        phrase_words = phrase.split()
        if len(phrase_words) <= len(words):
            for i in range(len(words) - len(phrase_words) + 1):
                if words[i : i + len(phrase_words)] == phrase_words:
                    return (cmd, steps)

    return (None, None)


def normalize_for_commands(text: str) -> str:
    """
    Light normalization to counter common Whisper variants/clipping:
    - "initialise" -> "initialize"
    - "right 10 steps" -> "move right 10 steps" (same for left/up/down/forward/back)
    - common init phrasing mistakes -> map toward known triggers
    """
    t = (text or "").strip()
    if not t:
        return t

    t = t.lower()
    t = re.sub(r"[^\w\s\.]", " ", t)  # keep periods for a moment
    t = t.replace(".", " ")
    t = re.sub(r"\s+", " ", t).strip()

    # British spelling sometimes appears
    if t == "initialise":
        t = "initialize"

    # "horizontal position" is a common hallucination for "original position"
    t = t.replace("horizontal position", "original position")
    t = t.replace("home position", "original position")

    # If the command word got clipped, prefix a likely verb
    dir_words = ("left", "right", "up", "down", "forward", "back", "backward")
    if t.split(" ", 1)[0] in dir_words:
        t = f"move {t}"

    return t


class ContinuousWhisperListener:
    """
    Continuous microphone listener that mimics Vosk-style behavior:
    - keeps listening
    - detects "utterances" based on energy + silence
    - runs Whisper on each utterance
    - emits one final text per utterance
    """

    def __init__(
        self,
        model,
        *,
        sample_rate: int = 16000,
        device: int | None = None,
        block_ms: int = 30,
        start_rms: float = 0.015,
        end_rms: float = 0.010,
        pre_roll_s: float = 0.25,
        min_utterance_s: float = 0.35,
        max_utterance_s: float = 5.0,
        silence_end_s: float = 1.00,
        level_ema_alpha: float = 0.2,
        language: str = "en",
        initial_prompt: str | None = None,
    ):
        self.model = model
        self.sample_rate = int(sample_rate)
        self.device = device
        self.block_ms = int(block_ms)
        self.block_frames = max(1, int(self.sample_rate * (self.block_ms / 1000.0)))

        # Simple hysteresis gate (start threshold > end threshold)
        self.start_rms = float(start_rms)
        self.end_rms = float(end_rms)

        self.pre_roll_s = float(pre_roll_s)
        self.min_utterance_s = float(min_utterance_s)
        self.max_utterance_s = float(max_utterance_s)
        self.silence_end_s = float(silence_end_s)
        self.level_ema_alpha = float(level_ema_alpha)

        self.language = language
        self.initial_prompt = initial_prompt

        self._audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stream: sd.InputStream | None = None

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[MIC] Audio status: {status}", file=sys.stderr)
        if not self._running:
            return
        # `indata` is a numpy float32 array shaped (frames, channels)
        self._audio_q.put(indata.copy())

    @staticmethod
    def _rms(x: np.ndarray) -> float:
        x = np.asarray(x, dtype=np.float32)
        return float(np.sqrt(np.mean(x * x) + 1e-12))

    def _transcribe(self, audio_1d: np.ndarray) -> str:
        t0 = time.time()
        result = self.model.transcribe(
            audio_1d,
            language=self.language,
            task="transcribe",
            fp16=False,
            condition_on_previous_text=False,
            initial_prompt=self.initial_prompt,
            temperature=0.0,
            beam_size=1,
            best_of=1,
        )
        dt = time.time() - t0
        text = (result.get("text") or "").strip()
        print(f"[WHISPER] {dt:.2f}s -> {text!r}")
        return text

    def _process_loop(self, on_text_callback):
        print("[LISTENER] Continuous recognition loop started.")

        in_utt = False
        utt_chunks: list[np.ndarray] = []
        utt_frames = 0
        silence_frames = 0
        level_ema: float | None = None

        # Keep a short rolling buffer so we don't clip the first word.
        pre_roll_frames = int(self.pre_roll_s * self.sample_rate)
        pre_roll: "deque[np.ndarray]" = deque()
        pre_roll_len = 0

        min_frames = int(self.min_utterance_s * self.sample_rate)
        max_frames = int(self.max_utterance_s * self.sample_rate)
        silence_end_frames = int(self.silence_end_s * self.sample_rate)

        while self._running:
            try:
                chunk = self._audio_q.get(timeout=0.2)
            except queue.Empty:
                continue

            mono = chunk[:, 0] if chunk.ndim == 2 else chunk
            level = self._rms(mono)

            # Smooth RMS slightly so brief dips between words don't end the utterance.
            if level_ema is None:
                level_ema = level
            else:
                a = self.level_ema_alpha
                level_ema = (a * level) + ((1.0 - a) * level_ema)

            # Maintain pre-roll while NOT in an utterance.
            if not in_utt:
                pre_roll.append(mono)
                pre_roll_len += len(mono)
                while pre_roll_len > pre_roll_frames and pre_roll:
                    dropped = pre_roll.popleft()
                    pre_roll_len -= len(dropped)

            if not in_utt:
                if level_ema >= self.start_rms:
                    # start utterance
                    in_utt = True
                    # include pre-roll so we capture the first word reliably
                    if pre_roll:
                        utt_chunks = list(pre_roll) + [mono]
                        utt_frames = pre_roll_len + len(mono)
                    else:
                        utt_chunks = [mono]
                        utt_frames = len(mono)
                    silence_frames = 0
                    pre_roll.clear()
                    pre_roll_len = 0
                continue

            # We are in utterance
            utt_chunks.append(mono)
            utt_frames += len(mono)

            if level_ema < self.end_rms:
                silence_frames += len(mono)
            else:
                silence_frames = 0

            # End utterance conditions:
            # - enough silence after speech
            # - or max utterance duration reached
            # Also, don't let a tiny initial pause end the utterance too early.
            end_due_to_silence = (utt_frames >= min_frames) and (silence_frames >= silence_end_frames)
            end_due_to_max = utt_frames >= max_frames

            if end_due_to_silence or end_due_to_max:
                audio = np.concatenate(utt_chunks, axis=0)

                # Drop too-short segments (usually clicks / noise)
                if len(audio) >= min_frames:
                    text = self._transcribe(audio)
                    if text:
                        try:
                            on_text_callback(text)
                        except Exception as exc:
                            print(f"[LISTENER] Callback error: {exc}", file=sys.stderr)

                in_utt = False
                utt_chunks = []
                utt_frames = 0
                silence_frames = 0
                level_ema = None

        print("[LISTENER] Continuous recognition loop stopped.")

    def start(self, on_text_callback):
        if self._running:
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._process_loop, args=(on_text_callback,), daemon=True
        )
        self._thread.start()

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            blocksize=self.block_frames,
            channels=1,
            dtype="float32",
            device=self.device,
            callback=self._audio_callback,
        )
        self._stream.__enter__()
        print(
            "[MIC] Input stream started. Speak commands continuously; pause briefly between commands."
        )

    def stop(self):
        if not self._running:
            return
        self._running = False
        if self._stream is not None:
            try:
                self._stream.__exit__(None, None, None)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)


def main():
    parser = argparse.ArgumentParser(description="Quick mic test for openai-whisper.")
    parser.add_argument("--model", default="base.en", help="e.g. tiny.en, base.en, small.en")
    parser.add_argument("--duration", type=float, default=3.5, help="recording duration in seconds")
    parser.add_argument("--sr", type=int, default=16000, help="sample rate (Hz)")
    parser.add_argument("--device", type=int, default=None, help="sounddevice input device index")
    parser.add_argument("--language", default="en", help="language code, e.g. en")
    parser.add_argument("--loop", action="store_true", help="repeat forever until Ctrl+C")
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="continuous mode (Vosk-like): auto-detect phrases and transcribe each",
    )
    parser.add_argument("--start-rms", type=float, default=0.015, help="speech start RMS threshold")
    parser.add_argument("--end-rms", type=float, default=0.010, help="speech end RMS threshold")
    parser.add_argument("--silence-end", type=float, default=1.00, help="seconds of silence to end phrase")
    parser.add_argument("--pre-roll", type=float, default=0.25, help="seconds of audio to keep before speech start")
    parser.add_argument("--min-utt", type=float, default=0.35, help="min utterance seconds to accept")
    parser.add_argument("--max-utt", type=float, default=5.0, help="max utterance seconds before forcing end")
    parser.add_argument("--ema-alpha", type=float, default=0.2, help="RMS smoothing alpha (0-1), higher = faster")
    parser.add_argument("--prompt", default=None, help="optional initial_prompt to bias command phrases")
    parser.add_argument(
        "--normalize",
        action="store_true",
        default=True,
        help="normalize transcripts toward known command phrases (default: on)",
    )
    parser.add_argument(
        "--no-normalize",
        action="store_false",
        dest="normalize",
        help="disable transcript normalization",
    )
    args = parser.parse_args()

    model = _load_model(args.model)

    print("[WHISPER] Tips: short phrases work best. Pause briefly at the end of each command.")
    try:
        if args.continuous:
            listener = ContinuousWhisperListener(
                model,
                sample_rate=args.sr,
                device=args.device,
                language=args.language,
                start_rms=args.start_rms,
                end_rms=args.end_rms,
                silence_end_s=args.silence_end,
                pre_roll_s=args.pre_roll,
                min_utterance_s=args.min_utt,
                max_utterance_s=args.max_utt,
                level_ema_alpha=args.ema_alpha,
                initial_prompt=args.prompt,
            )

            def on_text(text: str):
                raw = (text or "").strip()
                norm = normalize_for_commands(raw) if args.normalize else raw
                cmd, steps = parse_direction_command(norm)
                if cmd:
                    print(f"[FINAL] raw={raw!r} norm={norm!r} -> {cmd} ({steps:g} steps)")
                else:
                    print(f"[FINAL] raw={raw!r} norm={norm!r} -> (no command match)")

            listener.start(on_text)
            while True:
                time.sleep(0.25)

        while True:
            input("\nPress Enter to record...")
            audio = _record_audio(args.duration, args.sr, args.device)
            t0 = time.time()
            result = model.transcribe(
                audio,
                language=args.language,
                task="transcribe",
                fp16=False,
                condition_on_previous_text=False,
                initial_prompt=args.prompt,
                temperature=0.0,
                beam_size=1,
                best_of=1,
            )
            dt = time.time() - t0
            text = (result.get("text") or "").strip()
            print(f"[WHISPER] {dt:.2f}s -> {text!r}")
            if not args.loop:
                return 0
    except KeyboardInterrupt:
        print("\n[WHISPER] Stopped.")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
