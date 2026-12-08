from __future__ import annotations

import inspect
import random
import threading
import time
import traceback
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Queue
from threading import Event
from typing import Any, Protocol

import numpy as np

from soca.core import (
    AudioSink,
    EndpointConfig,
    LLMUsage,
    ResolvedVoiceRuntimeConfig,
    SoundDevicePlayer,
    StreamingEvent,
    TurnUsage,
    VoiceRuntimeBundle,
    VoiceRuntimeWarmupError,
    audio_duration_ms,
    build_voice_runtime,
    effective_endpoint_config,
    record_until_silence,
    warm_up_voice_runtime,
)
from soca.core.repair import (
    RepairAction,
    RepairChoice,
    RepairKind,
    RepairTimings,
    default_repair_catalog,
)
from soca.core.text_chunking import normalize_text_for_tts
from soca.memory import SessionMemory
from soca.tts import VALTEC_TTS_CONFIG


@dataclass(frozen=True)
class VoiceMonitorEvent:
    type: str
    text: str = ""
    latency_ms: float | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    usage: TurnUsage | None = None


class VoiceRuntimeBuilder(Protocol):
    def __call__(
        self,
        config: ResolvedVoiceRuntimeConfig,
        *,
        session_memory: SessionMemory | None,
    ) -> VoiceRuntimeBundle: ...


VoiceRecorder = Callable[..., np.ndarray]
VoiceEventQueue = Queue[VoiceMonitorEvent | None]
_ASSISTANT_LEVEL_FRAME_MS = 48


def _assistant_level_stream(
    queue: VoiceEventQueue,
    audio: np.ndarray,
    sample_rate: int,
    *,
    chunk_index: int,
    stop_event: Event | None,
    interrupt_event: Event | None,
) -> threading.Thread | None:
    """Publish a timed RMS envelope for PCM that has entered playback.

    The desktop never receives audio samples. It receives only the RMS values
    for the same generated PCM whose playback has just been announced. Timing
    the envelope to the sample rate keeps the visual in step with speech
    instead of manufacturing a generic ``speaking`` animation.
    """
    if sample_rate <= 0:
        return None

    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    samples = np.ascontiguousarray(np.squeeze(samples), dtype=np.float32)
    if samples.ndim != 1 or samples.size == 0:
        return None

    frame_samples = max(1, round(sample_rate * _ASSISTANT_LEVEL_FRAME_MS / 1000))

    def cancelled() -> bool:
        return (stop_event is not None and stop_event.is_set()) or (
            interrupt_event is not None and interrupt_event.is_set()
        )

    def run() -> None:
        deadline = time.perf_counter()
        for start in range(0, len(samples), frame_samples):
            if cancelled():
                return
            frame = samples[start : start + frame_samples]
            rms = float(np.sqrt(np.mean(np.square(frame))))
            if not np.isfinite(rms):
                rms = 0.0
            queue.put(
                VoiceMonitorEvent(
                    "voice_level",
                    "Assistant level",
                    metadata={
                        "rms": min(1.0, max(0.0, rms)),
                        "source": "assistant",
                        "chunk_index": chunk_index,
                    },
                )
            )
            deadline += len(frame) / sample_rate
            while True:
                if cancelled():
                    return
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    break
                # Keep cancellation responsive without busy-waiting for the
                # next audio frame.
                time.sleep(min(0.02, remaining))

    thread = threading.Thread(
        target=run,
        daemon=True,
        name=f"soca-assistant-level-{chunk_index}",
    )
    thread.start()
    return thread


class VoiceMonitorController:
    """Thread-side adapter from VoicePipeline streaming events to UI events."""

    def __init__(
        self,
        config: ResolvedVoiceRuntimeConfig,
        *,
        runtime_builder: VoiceRuntimeBuilder = build_voice_runtime,
        recorder: VoiceRecorder = record_until_silence,
        player: AudioSink | None = None,
        warmup: bool = True,
        session_memory: SessionMemory | None = None,
        repair_timings: RepairTimings | None = None,
        input_device: str | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config = config
        self.runtime_builder = runtime_builder
        self.recorder = recorder
        self.player = player or SoundDevicePlayer()
        self.warmup = warmup
        self.session_memory = session_memory
        self.repair_timings = repair_timings or RepairTimings()
        self.input_device = input_device
        # The silence policy needs a controllable monotonic clock for deterministic
        # scheduling tests. Playback envelopes deliberately keep using the real
        # clock above: a simulated policy clock must never stall their thread.
        self._clock = clock
        self.repair_catalog = default_repair_catalog()
        self.bundle: VoiceRuntimeBundle | None = None
        self._warmed_up = False
        self._idle_started_at: float | None = None
        self._no_reply_rng = random.Random()
        self._recent_no_reply_prompt_ids: deque[str] = deque(maxlen=8)
        # A DuplexAecSink player does barge-in (AEC + VAD) inline and exposes a
        # ``captured`` carry-over buffer; a plain/fake player (tests) does not.
        self._supports_barge_in = hasattr(self.player, "captured")
        # Audio kept from a barge-in interrupt, prepended to the next recording.
        self._pending_prefix: np.ndarray | None = None
        # Passive silence: SoCa periodically calls out the playful "alo, có ai
        # không? / moshi moshi?" greetings (no_input.attempt_1), cycling without
        # repeats. It only winds down (sleep + handover) after a long quiet.
        self._silence_callouts_done = 0
        self._stop_reason = ""

    def run_turn(self, queue: VoiceEventQueue) -> None:
        """Run one microphone turn and push normalized events to ``queue``."""
        stop_event = Event()
        self.run_loop(queue, stop_event=stop_event, max_turns=1)

    def run_loop(
        self,
        queue: VoiceEventQueue,
        *,
        stop_event: Event,
        max_turns: int | None = None,
    ) -> None:
        """Run the continuous voice loop and stream events to ``queue``.

        This method is synchronous by design: it runs in one worker thread.
        Textual's main thread consumes the queue and owns all widget writes.
        """
        # A controller instance can be reused after an explicit stop. Silence
        # policy is session-scoped, so never carry the previous session's clock,
        # callout budget or terminal reason into a new voice loop.
        self._idle_started_at = None
        self._silence_callouts_done = 0
        self._stop_reason = ""
        turns = 0
        try:
            bundle = self._ensure_bundle(queue)
            queue.put(
                VoiceMonitorEvent(
                    "loop_started",
                    "Voice loop started",
                    metadata={"profile": self.config.profile_key},
                )
            )
            self._ensure_idle_clock()

            while not stop_event.is_set():
                turns += 1
                queue.put(
                    VoiceMonitorEvent(
                        "turn_start",
                        "Voice turn started",
                        metadata={"turn_index": turns},
                    )
                )
                if self._supports_barge_in:
                    queue.put(
                        VoiceMonitorEvent(
                            "barge_in",
                            "Barge-in armed",
                            metadata={"phase": "armed"},
                        )
                    )
                self._run_one_turn(bundle, queue, stop_event=stop_event)
                if stop_event.is_set():
                    break
                queue.put(
                    VoiceMonitorEvent(
                        "turn_end",
                        "Voice turn ended",
                        metadata={"turn_index": turns},
                    )
                )
                if max_turns is not None and turns >= max_turns:
                    break

            queue.put(
                VoiceMonitorEvent(
                    "loop_stopped",
                    "Voice loop stopped",
                    metadata={
                        "turns": turns,
                        "requested": stop_event.is_set(),
                        "stop_reason": self._stop_reason,
                    },
                )
            )
        except Exception as exc:  # pragma: no cover - terminal/runtime boundary
            queue.put(
                VoiceMonitorEvent(
                    "error",
                    str(exc),
                    metadata={"traceback": traceback.format_exc()},
                )
            )
        finally:
            try:
                self.stop()
            except Exception as exc:  # noqa: BLE001 - expose cleanup through the queue
                queue.put(
                    VoiceMonitorEvent(
                        "error",
                        str(exc),
                        metadata={"phase": "cleanup", "traceback": traceback.format_exc()},
                    )
                )
            queue.put(None)

    def stop(self) -> None:
        bundle = self.bundle
        if bundle is not None:
            cancel = getattr(bundle.llm, "cancel", None)
            if callable(cancel):
                cancel()
        failures: list[tuple[str, Exception]] = []
        try:
            self.player.stop()
        except Exception as exc:  # noqa: BLE001 - continue closing runtime components
            failures.append(("audio", exc))
        if bundle is not None:
            try:
                bundle.close()
            except Exception as exc:  # noqa: BLE001 - continue deterministic teardown
                failures.append(("runtime", exc))
            else:
                if self.bundle is bundle:
                    self.bundle = None
        if failures:
            details = "; ".join(f"{name}: {error}" for name, error in failures)
            raise RuntimeError(f"Voice controller cleanup failed: {details}") from failures[0][1]

    def _ensure_bundle(self, queue: VoiceEventQueue) -> VoiceRuntimeBundle:
        if self.bundle is not None:
            return self.bundle

        queue.put(
            VoiceMonitorEvent(
                "loading",
                "Loading ASR",
                metadata={
                    "profile": self.config.profile_key,
                    "asr_model": self.config.asr_model,
                    "llm_model": self.config.llm_model,
                    "tts_model": VALTEC_TTS_CONFIG.key,
                    "voice": self.config.tts_voice,
                },
            )
        )
        t0 = time.perf_counter()
        self.bundle = self._build_runtime_bundle()
        endpoint_config = self._endpoint_config(self.bundle)
        queue.put(
            VoiceMonitorEvent(
                "ready",
                "Voice runtime ready",
                latency_ms=(time.perf_counter() - t0) * 1000,
                metadata={
                    "memory_status": self.bundle.memory_status,
                    "knowledge_status": self.bundle.knowledge_status,
                    "asr_guard_status": self.bundle.asr_guard_status,
                    "smart_turn_enabled": self.bundle.turn_detector is not None,
                    "adaptive_endpoint": self.bundle.config.adaptive_endpoint,
                    "endpoint_floor_ms": endpoint_config.floor_silence_ms,
                    "endpoint_ceil_ms": endpoint_config.ceil_silence_ms,
                    "llm_backend": (
                        self.bundle.llm_settings.backend
                        if self.bundle.llm_settings is not None
                        else "unknown"
                    ),
                    "llm_provider": (
                        self.bundle.llm_settings.provider_key
                        if self.bundle.llm_settings is not None
                        else ""
                    ),
                    "llm_model": (
                        self.bundle.llm_settings.model_id
                        if self.bundle.llm_settings is not None
                        else self.bundle.config.llm_model
                    ),
                },
            )
        )

        if self.warmup and not self._warmed_up:
            warmup_results = warm_up_voice_runtime(self.bundle)
            for result in warmup_results:
                queue.put(
                    VoiceMonitorEvent(
                        "warmup",
                        result.component,
                        latency_ms=result.latency_ms,
                        metadata={"ok": result.ok, "detail": result.detail},
                    )
                )
            failures = [result for result in warmup_results if not result.ok]
            if failures:
                cleanup_error: Exception | None = None
                try:
                    self.bundle.close()
                except Exception as exc:  # noqa: BLE001 - preserve warmup and cleanup failure
                    cleanup_error = exc
                finally:
                    self.bundle = None
                if cleanup_error is not None:
                    raise RuntimeError(
                        f"Voice warmup failed and cleanup failed: {cleanup_error}"
                    ) from cleanup_error
                raise VoiceRuntimeWarmupError(tuple(failures))
            self._warmed_up = True

        return self.bundle

    def _build_runtime_bundle(self) -> VoiceRuntimeBundle:
        return self.runtime_builder(self.config, session_memory=self.session_memory)

    def _endpoint_config(self, bundle: VoiceRuntimeBundle) -> EndpointConfig:
        return effective_endpoint_config(
            EndpointConfig(
                endpoint_silence_ms=self.config.endpoint_silence_ms,
                max_record_ms=self.config.max_record_ms,
                partial_interval_ms=bundle.partial_interval_ms,
                adaptive=self.config.adaptive_endpoint,
                input_device=self.input_device,
            )
        )

    def _run_one_turn(
        self,
        bundle: VoiceRuntimeBundle,
        queue: VoiceEventQueue,
        *,
        stop_event: Event | None = None,
    ) -> None:
        endpoint_config = self._endpoint_config(bundle)
        queue.put(
            VoiceMonitorEvent(
                "recording",
                "Listening",
                metadata={
                    "asr_model": bundle.config.asr_model,
                    "smart_turn_enabled": bundle.turn_detector is not None,
                    "adaptive_endpoint": endpoint_config.adaptive,
                    "endpoint_floor_ms": endpoint_config.floor_silence_ms,
                    "endpoint_ceil_ms": endpoint_config.ceil_silence_ms,
                    "input_device": self.input_device,
                },
            )
        )
        t0 = time.perf_counter()
        if self._supports_barge_in:
            # Close any duplex stream left open by the previous turn (incl. a
            # passive-silence callout) so the recorder can reclaim the mic.
            self.player.stop()
        record_kwargs: dict[str, Any] = {
            "config": endpoint_config,
            "stop_event": stop_event,
            "turn_detector": bundle.turn_detector,
        }
        live_level_received = False
        if self._recorder_accepts("on_level"):

            def on_level(rms: float) -> None:
                nonlocal live_level_received
                if not isinstance(rms, (int, float)) or not np.isfinite(rms):
                    return
                live_level_received = True
                queue.put(
                    VoiceMonitorEvent(
                        "voice_level",
                        "Voice level",
                        metadata={"rms": min(1.0, max(0.0, float(rms))), "source": "microphone"},
                    )
                )

            record_kwargs["on_level"] = on_level
        if self._pending_prefix is not None:
            record_kwargs["prefix"] = self._pending_prefix
            self._pending_prefix = None
        if bundle.partial_enabled and self._recorder_accepts("on_partial"):

            def on_partial(committed: str, tentative: str) -> None:
                query = f"{committed} {tentative}".strip()
                queue.put(
                    VoiceMonitorEvent(
                        "asr_partial",
                        query,
                        metadata={"committed": committed, "tentative": tentative},
                    )
                )

            record_kwargs["on_partial"] = on_partial
            record_kwargs["partial_transcriber"] = self._build_partial_transcriber(bundle)
        audio = self.recorder(bundle.detector, **record_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000
        if stop_event is not None and stop_event.is_set():
            return
        has_speech = self._audio_has_speech(bundle, audio)
        queue.put(
            VoiceMonitorEvent(
                "recorded",
                "Recorded",
                latency_ms=latency_ms,
                metadata={
                    "samples": int(len(audio)),
                    "duration_s": len(audio) / 16000 if len(audio) else 0.0,
                    "speech_detected": has_speech,
                },
            )
        )
        # Legacy/custom recorders that do not invoke `on_level` retain a single
        # truthful reading once capture completes. The normal recorder emits a
        # frame-level envelope above, so it does not duplicate the last block.
        if len(audio) and not live_level_received:
            rms = float(np.sqrt(np.mean(np.square(audio.astype(np.float32, copy=False)))))
            queue.put(
                VoiceMonitorEvent(
                    "voice_level",
                    "Voice level",
                    metadata={"rms": min(1.0, rms), "source": "microphone"},
                )
            )
        if not has_speech:
            self._handle_passive_silence(bundle, queue, stop_event=stop_event)
            return

        self._mark_user_spoke()
        queue.put(VoiceMonitorEvent("transcribing", "Transcribing"))
        self._stream_pipeline_events(bundle, audio, queue, stop_event=stop_event)

    def _recorder_accepts(self, name: str) -> bool:
        """Signature-guard like _turn_streaming: old fake recorders do not break."""

        try:
            params = inspect.signature(self.recorder).parameters
        except (TypeError, ValueError):
            return False
        return name in params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
        )

    @staticmethod
    def _build_partial_transcriber(bundle):
        def transcribe(audio):
            return bundle.asr.transcribe_partial(audio).text

        return transcribe

    def _stream_pipeline_events(
        self,
        bundle: VoiceRuntimeBundle,
        audio: np.ndarray,
        queue: VoiceEventQueue,
        *,
        stop_event: Event | None = None,
    ) -> None:
        runtime_meta: dict[str, Any] = {}
        first_tts_meta: dict[str, Any] | None = None
        tts_chunks = 0
        tts_audio: dict[int, tuple[np.ndarray, int]] = {}
        assistant_level_threads: list[threading.Thread] = []

        # The DuplexAecSink player sets ``interrupt_event`` from inside ``play`` when
        # it hears sustained speech (no separate listener thread needed).
        interrupt_event = threading.Event() if self._supports_barge_in else None
        stream_kwargs: dict[str, Any] = {"audio_sink": self.player}
        if interrupt_event is not None:
            stream_kwargs["interrupt_event"] = interrupt_event

        progress_setter = getattr(bundle.assistant_runtime, "set_progress_callback", None)
        if callable(progress_setter):
            progress_setter(
                lambda stage: queue.put(
                    VoiceMonitorEvent(
                        "progress",
                        metadata={"stage": str(stage)},
                    )
                )
            )
        try:
            for event in bundle.pipeline.turn_streaming(audio, **stream_kwargs):
                metadata = dict(event.metadata or {})
                usage: TurnUsage | None = None
                playback_level_input: tuple[np.ndarray, int, int] | None = None

                if event.type == "runtime":
                    runtime_meta = metadata
                elif event.type == "tts":
                    tts_chunks += 1
                    first_tts_meta = first_tts_meta or metadata
                    chunk_index = metadata.get("chunk_index")
                    if (
                        isinstance(chunk_index, int)
                        and chunk_index >= 0
                        and event.audio is not None
                        and isinstance(event.sample_rate, int)
                        and event.sample_rate > 0
                    ):
                        tts_audio[chunk_index] = (event.audio, event.sample_rate)
                elif event.type == "playback_started":
                    chunk_index = metadata.get("chunk_index")
                    playback_chunk_index = (
                        int(chunk_index) if isinstance(chunk_index, int) else None
                    )
                    if playback_chunk_index is not None:
                        playback_audio = tts_audio.pop(playback_chunk_index, None)
                        if playback_audio is not None:
                            playback_level_input = (
                                playback_audio[0],
                                playback_audio[1],
                                playback_chunk_index,
                            )
                elif event.type == "done":
                    if metadata.get("interrupted") and self._supports_barge_in:
                        queue.put(
                            VoiceMonitorEvent(
                                "barge_in",
                                "Barge-in detected",
                                metadata={"phase": "fired", "source": "duplex_aec"},
                            )
                        )
                        # Keep the (echo-cancelled) interrupting words for next turn.
                        self._pending_prefix = getattr(self.player, "captured", None)
                    usage = _build_voice_usage(
                        event=event,
                        runtime_meta=runtime_meta,
                        first_tts_meta=first_tts_meta,
                        tts_chunks=tts_chunks,
                    )
                    self._mark_idle_from_done_event(event)

                queue.put(_to_monitor_event(event, usage=usage))
                # The Voice UI must observe playback itself before it observes
                # the PCM envelope derived from that playback.
                if playback_level_input is not None:
                    level_thread = _assistant_level_stream(
                        queue,
                        playback_level_input[0],
                        playback_level_input[1],
                        chunk_index=playback_level_input[2],
                        stop_event=stop_event,
                        interrupt_event=interrupt_event,
                    )
                    if level_thread is not None:
                        assistant_level_threads.append(level_thread)
        finally:
            if callable(progress_setter):
                progress_setter(None)
            if self._supports_barge_in:
                self.player.stop()  # close duplex stream so the recorder reclaims the mic
            for level_thread in assistant_level_threads:
                level_thread.join()

    def _audio_has_speech(self, bundle: VoiceRuntimeBundle, audio: np.ndarray) -> bool:
        if len(audio) == 0:
            return False

        speech_timestamps = getattr(bundle.detector, "speech_timestamps", None)
        if speech_timestamps is None:
            # Unit tests often use a plain object detector. Keep test-double behavior
            # there: non-empty fake audio is treated as speech.
            return True

        try:
            return bool(speech_timestamps(audio))
        except Exception:
            # A VAD failure should not silently drop user input. Let the normal
            # ASR/repair path decide instead.
            return True

    def _ensure_idle_clock(self) -> None:
        if self._idle_started_at is None:
            self._idle_started_at = self._clock()

    def _mark_user_spoke(self) -> None:
        # A real turn clears the silence clock and the call-out counter.
        self._idle_started_at = None
        self._silence_callouts_done = 0

    def _mark_idle_from_done_event(self, event: StreamingEvent) -> None:
        # SoCa finished talking — start counting silence from now.
        self._idle_started_at = self._clock()

    def _handle_passive_silence(
        self,
        bundle: VoiceRuntimeBundle,
        queue: VoiceEventQueue,
        *,
        stop_event: Event | None,
    ) -> None:
        if self._idle_started_at is None:
            self._idle_started_at = self._clock()
        silence_ms = (self._clock() - self._idle_started_at) * 1000

        max_callouts = self.repair_timings.max_followups
        if self._silence_callouts_done >= max_callouts:
            self._stop_reason = "passive_silence_callout_limit"
            if stop_event is not None:
                stop_event.set()
            return

        # Not time for the next call-out yet → keep listening quietly.
        next_callout_at_ms = (
            self._silence_callouts_done + 1
        ) * self.repair_timings.followup_interval_ms
        if silence_ms < next_callout_at_ms:
            return

        # Playful presence check: cycle the no_input.attempt_1 greetings
        # ("alo, có ai không? / moshi moshi? / annyeong?") without repeats.
        choice = self.repair_catalog.select(
            RepairKind.NO_INPUT,
            "attempt_1",
            rng=self._no_reply_rng,
            recent_ids=tuple(self._recent_no_reply_prompt_ids),
        )
        self._recent_no_reply_prompt_ids.append(choice.prompt_id)
        self._silence_callouts_done += 1
        self._speak_no_reply_choice(
            bundle, queue, choice, silence_ms=silence_ms, stop_event=stop_event
        )

    def _speak_no_reply_choice(
        self,
        bundle: VoiceRuntimeBundle,
        queue: VoiceEventQueue,
        choice: RepairChoice,
        *,
        silence_ms: float,
        stop_event: Event | None,
    ) -> None:
        turn_start = time.perf_counter()
        leaves_voice = choice.action in (RepairAction.SLEEP_VOICE, RepairAction.HANDOVER_TO_CHAT)
        shutdown_after_callout = (
            choice.kind is RepairKind.NO_INPUT
            and self._silence_callouts_done >= self.repair_timings.max_followups
        )
        handover_target = "chat" if leaves_voice else None
        metadata = {
            "repair_kind": choice.kind.value,
            "repair_action": choice.action.value,
            "repair_attempt": self._silence_callouts_done,
            "handover_target": handover_target,
            "technical_reason": "passive_silence",
            "silence_ms": silence_ms,
            "shutdown_after_callout": shutdown_after_callout,
            "callout_interval_ms": self.repair_timings.followup_interval_ms,
            "max_callouts": self.repair_timings.max_followups,
        }
        queue.put(VoiceMonitorEvent("repair", choice.text, metadata=metadata))

        speech_text = normalize_text_for_tts(choice.text) or choice.text.strip()
        t0 = time.perf_counter()
        tts_result = bundle.tts.synthesize(speech_text)
        audio_ready = time.perf_counter()
        tts_metadata = {
            "chunk_index": 0,
            "ttfa_ms": (audio_ready - turn_start) * 1000,
            "tts_latency_ms": tts_result.latency_ms,
            "delivery": "repair",
            "repair_kind": choice.kind.value,
            "repair_action": choice.action.value,
        }
        queue.put(
            VoiceMonitorEvent(
                "tts",
                speech_text,
                latency_ms=(time.perf_counter() - t0) * 1000,
                metadata=tts_metadata,
            )
        )

        playback_metadata: dict[str, Any] = {
            **tts_metadata,
            "sync_granularity": "audio_chunk",
        }
        duration_ms = audio_duration_ms(len(tts_result.audio), tts_result.sample_rate)
        if duration_ms is not None:
            playback_metadata["audio_duration_ms"] = duration_ms
        queue.put(VoiceMonitorEvent("playback_started", speech_text, metadata=playback_metadata))
        level_thread = _assistant_level_stream(
            queue,
            tts_result.audio,
            tts_result.sample_rate,
            chunk_index=0,
            stop_event=stop_event,
            interrupt_event=None,
        )
        playback = self.player.play(tts_result.audio, tts_result.sample_rate, blocking=True)
        if level_thread is not None:
            level_thread.join()
        queue.put(
            VoiceMonitorEvent(
                "audio",
                speech_text,
                latency_ms=_maybe_float(getattr(playback, "latency_ms", None)),
                metadata={
                    **tts_metadata,
                    "playback_latency_ms": _maybe_float(getattr(playback, "latency_ms", None)),
                },
            )
        )
        queue.put(
            VoiceMonitorEvent(
                "done",
                choice.text,
                latency_ms=(time.perf_counter() - turn_start) * 1000,
                metadata={
                    "rejected": True,
                    "terminal_status": (
                        "cancelled"
                        if leaves_voice or shutdown_after_callout
                        else "needs_clarification"
                    ),
                    "rejection_reason": "passive_silence",
                    **metadata,
                },
            )
        )
        if shutdown_after_callout:
            self._stop_reason = "passive_silence_callout_limit"
        if (leaves_voice or shutdown_after_callout) and stop_event is not None:
            stop_event.set()


def _to_monitor_event(event: StreamingEvent, *, usage: TurnUsage | None) -> VoiceMonitorEvent:
    return VoiceMonitorEvent(
        type=event.type,
        text=event.text,
        latency_ms=event.latency_ms,
        metadata=dict(event.metadata or {}),
        usage=usage,
    )


def _build_voice_usage(
    *,
    event: StreamingEvent,
    runtime_meta: dict[str, Any],
    first_tts_meta: dict[str, Any] | None,
    tts_chunks: int,
) -> TurnUsage:
    done_meta = dict(event.metadata or {})
    first_tts = dict(first_tts_meta or {})
    route = str(done_meta.get("runtime_route") or runtime_meta.get("route") or "unknown")
    blocked = bool(done_meta.get("runtime_blocked") or runtime_meta.get("blocked") or False)
    llm = _coerce_llm_usage(runtime_meta.get("llm_usage"))

    return TurnUsage.from_voice(
        route=route,
        blocked=blocked,
        llm=llm,
        stage_latencies_ms=done_meta.get("stage_latencies_ms"),
        total_turn_latency_ms=event.latency_ms,
        first_tts_latency_ms=_maybe_float(first_tts.get("tts_latency_ms")),
        ttfa_ms=_maybe_float(first_tts.get("ttfa_ms")),
        tts_chunks=tts_chunks,
    )


def _coerce_llm_usage(value: Any) -> LLMUsage | None:
    if value is None:
        return None
    if isinstance(value, LLMUsage):
        return value
    if isinstance(value, dict):
        return LLMUsage(
            prompt_tokens=int(value.get("prompt_tokens") or 0),
            completion_tokens=int(value.get("completion_tokens") or 0),
            ttft_ms=_maybe_float(value.get("ttft_ms")) or 0.0,
            total_latency_ms=_maybe_float(value.get("total_latency_ms")) or 0.0,
            tokens_per_second=_maybe_float(value.get("tokens_per_second")) or 0.0,
        )
    return None


def _maybe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


__all__ = [
    "VoiceEventQueue",
    "VoiceMonitorController",
    "VoiceMonitorEvent",
    "VoiceRecorder",
    "VoiceRuntimeBuilder",
]
