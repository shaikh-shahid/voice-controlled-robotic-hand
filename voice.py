import json
import os
import queue
import re
import sys
import threading
import time
from collections import deque
from typing import Callable, Optional

import sounddevice as sd


def normalize_transcript(text: str) -> str:
    """
    Normalize recognizer output so downstream command parsing is robust.

    Whisper often adds punctuation / capitalization ("Go forward.") while Vosk
    returns lower-case tokens. This normalization keeps behavior consistent.
    """
    t = (text or "").strip().lower()
    if not t:
        return ""

    # Remove punctuation (keep word/number content)
    t = re.sub(r"[^\w\s]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()

    # Common Whisper variants
    if t == "initialise":
        t = "initialize"

    return t


class _VoskVoiceCommandListener:
    """
    Offline speech-to-text loop using Vosk.

    - Uses a mono RawInputStream at 16 kHz, int16 PCM bytes.
    - Calls ``on_text_callback(text)`` whenever a full phrase is recognized.
    """

    def __init__(
        self,
        model_path: str,
        device: Optional[int] = None,
        sample_rate: int = 16000,
        normalize: bool = True,
    ):
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "[VOICE] Vosk is not installed. Install it with:\n"
                "  pip install vosk\n"
            ) from exc

        SetLogLevel(-1)  # reduce Vosk logging

        if not model_path or not os.path.isdir(model_path):
            raise RuntimeError(
                f"[VOICE] Vosk model path '{model_path}' does not exist. "
                "Download and unpack a model, then update VOSK_MODEL_PATH."
            )

        print(f"[VOICE] Using Vosk. Loading model from: {model_path}")
        self.sample_rate = int(sample_rate)
        self.device = device
        self.normalize = normalize

        self.model = Model(model_path=model_path)
        self.recognizer = KaldiRecognizer(self.model, self.sample_rate)

        self.audio_queue: "queue.Queue[bytes]" = queue.Queue()
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.stream: Optional[sd.RawInputStream] = None

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[VOICE] Audio status: {status}")
        if not self.running:
            return
        self.audio_queue.put(bytes(indata))

    def _process_loop(self, on_text_callback: Callable[[str], None]):
        print("[VOICE] Vosk recognition loop started.")
        while self.running:
            try:
                data = self.audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                if self.recognizer.AcceptWaveform(data):
                    result = json.loads(self.recognizer.Result())
                    text = (result.get("text") or "").strip()
                    if not text:
                        continue
                    norm = normalize_transcript(text) if self.normalize else text
                    if norm:
                        print(f"[VOICE] Final text: {norm}")
                        on_text_callback(norm)
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[VOICE] Error in Vosk recognition loop: {exc}")
                continue

    def start(self, on_text_callback: Callable[[str], None]):
        if self.running:
            print("[VOICE] Listener already running.")
            return

        self.running = True
        self.thread = threading.Thread(
            target=self._process_loop, args=(on_text_callback,), daemon=True
        )
        self.thread.start()

        try:
            self.stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=8000,
                device=self.device,
                dtype="int16",
                channels=1,
                callback=self._audio_callback,
            )
            self.stream.__enter__()
            print("[VOICE] Audio input stream started.")
        except Exception as exc:
            print(f"[VOICE] Failed to start audio input stream: {exc}")
            self.running = False
            if self.stream is not None:
                try:
                    self.stream.__exit__(None, None, None)
                except Exception:
                    pass
            raise

    def stop(self):
        if not self.running:
            return

        print("[VOICE] Stopping voice listener...")
        self.running = False
        if self.stream is not None:
            try:
                self.stream.__exit__(None, None, None)
            except Exception as exc:  # pragma: no cover - defensive
                print(f"[VOICE] Error stopping audio stream: {exc}")
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        print("[VOICE] Voice listener stopped.")


class _WhisperVoiceCommandListener:
    """
    Continuous microphone listener that mimics Vosk-style "final phrase" events
    by segmenting audio via an energy/silence gate, then transcribing each segment
    with Whisper.
    """

    def __init__(
        self,
        *,
        whisper_model: str = "base.en",
        language: str = "en",
        device: Optional[int] = None,
        sample_rate: int = 16000,
        normalize: bool = True,
        initial_prompt: str | None = None,
        # VAD-ish segmentation knobs
        block_ms: int = 30,
        start_rms: float = 0.015,
        end_rms: float = 0.010,
        pre_roll_s: float = 0.25,
        min_utterance_s: float = 0.35,
        max_utterance_s: float = 5.0,
        silence_end_s: float = 1.00,
        level_ema_alpha: float = 0.2,
    ):
        try:
            import numpy as np  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "[VOICE] numpy is required for Whisper backend. Install it with:\n"
                "  pip install numpy\n"
            ) from exc

        try:
            import whisper  # type: ignore
        except Exception as exc:
            raise RuntimeError(
                "[VOICE] openai-whisper is not installed. Install it with:\n"
                "  pip install -U openai-whisper\n"
            ) from exc

        self._np = np
        self._whisper = whisper
        self.device = device
        self.sample_rate = int(sample_rate)
        self.normalize = normalize
        self.language = language
        self.initial_prompt = initial_prompt

        self.block_ms = int(block_ms)
        self.block_frames = max(1, int(self.sample_rate * (self.block_ms / 1000.0)))
        self.start_rms = float(start_rms)
        self.end_rms = float(end_rms)
        self.pre_roll_s = float(pre_roll_s)
        self.min_utterance_s = float(min_utterance_s)
        self.max_utterance_s = float(max_utterance_s)
        self.silence_end_s = float(silence_end_s)
        self.level_ema_alpha = float(level_ema_alpha)

        t0 = time.time()
        self.model = whisper.load_model(whisper_model)
        dt = time.time() - t0
        print(f"[VOICE] Using Whisper. Loaded model '{whisper_model}' in {dt:.1f}s")

        self._audio_q: "queue.Queue[np.ndarray]" = queue.Queue()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._stream: Optional[sd.InputStream] = None

    @staticmethod
    def _rms(np_mod, x) -> float:
        x = np_mod.asarray(x, dtype=np_mod.float32)
        return float(np_mod.sqrt(np_mod.mean(x * x) + 1e-12))

    def _transcribe(self, audio_1d):
        # Keep decoding deterministic and fast for command phrases.
        return self.model.transcribe(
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

    def _process_loop(self, on_text_callback: Callable[[str], None]):
        np = self._np
        print("[VOICE] Whisper recognition loop started.")

        in_utt = False
        utt_chunks = []
        utt_frames = 0
        silence_frames = 0
        level_ema: float | None = None

        pre_roll_frames = int(self.pre_roll_s * self.sample_rate)
        pre_roll: "deque" = deque()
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
            level = self._rms(np, mono)

            if level_ema is None:
                level_ema = level
            else:
                a = self.level_ema_alpha
                level_ema = (a * level) + ((1.0 - a) * level_ema)

            if not in_utt:
                pre_roll.append(mono)
                pre_roll_len += len(mono)
                while pre_roll_len > pre_roll_frames and pre_roll:
                    dropped = pre_roll.popleft()
                    pre_roll_len -= len(dropped)

                if level_ema >= self.start_rms:
                    in_utt = True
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

            utt_chunks.append(mono)
            utt_frames += len(mono)

            if level_ema < self.end_rms:
                silence_frames += len(mono)
            else:
                silence_frames = 0

            end_due_to_silence = (utt_frames >= min_frames) and (silence_frames >= silence_end_frames)
            end_due_to_max = utt_frames >= max_frames

            if end_due_to_silence or end_due_to_max:
                audio = np.concatenate(utt_chunks, axis=0)
                if len(audio) >= min_frames:
                    try:
                        result = self._transcribe(audio)
                        text = (result.get("text") or "").strip()
                        norm = normalize_transcript(text) if self.normalize else text
                        if norm:
                            print(f"[VOICE] Final text: {norm}")
                            on_text_callback(norm)
                    except Exception as exc:
                        print(f"[VOICE] Whisper transcribe error: {exc}", file=sys.stderr)

                in_utt = False
                utt_chunks = []
                utt_frames = 0
                silence_frames = 0
                level_ema = None

        print("[VOICE] Whisper recognition loop stopped.")

    def _audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[VOICE] Audio status: {status}", file=sys.stderr)
        if not self._running:
            return
        self._audio_q.put(indata.copy())

    def start(self, on_text_callback: Callable[[str], None]):
        if self._running:
            print("[VOICE] Listener already running.")
            return

        self._running = True
        self._thread = threading.Thread(
            target=self._process_loop, args=(on_text_callback,), daemon=True
        )
        self._thread.start()

        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                blocksize=self.block_frames,
                channels=1,
                dtype="float32",
                device=self.device,
                callback=self._audio_callback,
            )
            self._stream.__enter__()
            print("[VOICE] Audio input stream started.")
        except Exception as exc:
            self._running = False
            print(f"[VOICE] Failed to start audio input stream: {exc}")
            if self._stream is not None:
                try:
                    self._stream.__exit__(None, None, None)
                except Exception:
                    pass
            raise

    def stop(self):
        if not self._running:
            return
        print("[VOICE] Stopping voice listener...")
        self._running = False
        if self._stream is not None:
            try:
                self._stream.__exit__(None, None, None)
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        print("[VOICE] Voice listener stopped.")


class VoiceCommandListener:
    """
    Voice command listener with switchable backend.

    Backends:
    - backend="vosk": offline streaming STT (requires model_path directory)
    - backend="whisper": offline STT via openai-whisper (models auto-download)

    Both backends call `on_text_callback(text)` with a normalized transcript.
    """

    def __init__(
        self,
        model_path: str | None = None,
        *,
        backend: str = "vosk",
        device: Optional[int] = None,
        sample_rate: int = 16000,
        normalize: bool = True,
        # Whisper-only
        whisper_model: str = "base.en",
        language: str = "en",
        initial_prompt: str | None = None,
        block_ms: int = 30,
        start_rms: float = 0.015,
        end_rms: float = 0.010,
        pre_roll_s: float = 0.25,
        min_utterance_s: float = 0.35,
        max_utterance_s: float = 5.0,
        silence_end_s: float = 1.00,
        level_ema_alpha: float = 0.2,
    ):
        b = (backend or "vosk").lower().strip()
        if b in ("vosk", "kaldi"):
            if model_path is None:
                raise RuntimeError("[VOICE] model_path is required for backend='vosk'")
            self._impl = _VoskVoiceCommandListener(
                model_path=model_path,
                device=device,
                sample_rate=sample_rate,
                normalize=normalize,
            )
        elif b in ("whisper", "openai-whisper"):
            self._impl = _WhisperVoiceCommandListener(
                whisper_model=whisper_model,
                language=language,
                device=device,
                sample_rate=sample_rate,
                normalize=normalize,
                initial_prompt=initial_prompt,
                block_ms=block_ms,
                start_rms=start_rms,
                end_rms=end_rms,
                pre_roll_s=pre_roll_s,
                min_utterance_s=min_utterance_s,
                max_utterance_s=max_utterance_s,
                silence_end_s=silence_end_s,
                level_ema_alpha=level_ema_alpha,
            )
        else:
            raise RuntimeError(f"[VOICE] Unknown backend: {backend!r} (use 'vosk' or 'whisper')")

    def start(self, on_text_callback: Callable[[str], None]):
        return self._impl.start(on_text_callback)

    def stop(self):
        return self._impl.stop()