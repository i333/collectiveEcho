"""
TriggerPipeline — the state machine that runs on each wake-phrase detection.

Was a 100-line god method in main.py. Now a clean sequence of stages:

    1. Snapshot     — copy pre-buffer immediately (no blocking calls before this)
    2. Wake         — fire WLED ack/flash
    3. EarlyRespond — if memory has clips, start playback now (in parallel with capture)
    4. Capture      — record post-detection (adaptive end-of-utterance)
    5. Transcribe   — run ASR backend, locate phrase timing
    6. Emotion      — run emotion backend, attach to QualityReport
    7. Score        — derive overall quality score, decide save/reject
    8. Trim         — cut clip to phrase boundaries if found
    9. Respond      — if no early response, respond now informed by analysis
   10. Save         — persist clip + emotion into memory
   11. FadeOut      — settle LEDs back to idle

Each stage is a method on TriggerPipeline. The orchestrator (Mirror) wires
this up with concrete collaborators; this module owns ordering and side
effects between them.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import soundfile as sf

from modules import chorus
from modules.clip_enhancer import ClipEnhancer
from modules.effects import layer_clips, normalize_audio
from modules.emotion import EmotionReport
from modules.memory_store import ClipEntry, MemoryStore
from modules.mood import MoodState
from modules.quality import QualityAnalyzer, QualityReport

logger = logging.getLogger(__name__)


@dataclass
class PipelineContext:
    """Mutable state carried through the stages of one trigger."""
    phrase_type: str = "ily"
    trigger_time: datetime = field(default_factory=datetime.now)
    mood: MoodState | None = None

    pre_audio: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int16))
    clip: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.int16))
    clip_path: str = ""

    report: QualityReport | None = None
    responded_early: bool = False
    response_paths: list[str] = field(default_factory=list)
    # Set True once the lights-to-idle "mic ready" signal has been spawned.
    # Prevents _stage_fadeout from re-firing the visual transition.
    signal_ready_fired: bool = False
    # Speaker identification — populated by _stage_speaker if the
    # identifier is wired and the clip survives the quality gate.
    speaker_id: str = ""
    speaker_embedding: list = field(default_factory=list)
    # Embedding of whoever just spoke, taken from the pre-buffer BEFORE any
    # response plays, so the chorus can leave their own voice out.
    listener_embedding: np.ndarray | None = None


class TriggerPipeline:
    def __init__(self, cfg, audio_input, recorder, quality: QualityAnalyzer,
                 memory: MemoryStore, playback, wled, wled_rt=None,
                 mood_keeper=None, matcher=None, speaker=None):
        self.cfg = cfg
        self.audio_input = audio_input
        self.recorder = recorder
        self.quality = quality
        self.memory = memory
        self.playback = playback
        self.wled = wled
        self.wled_rt = wled_rt          # optional WLEDRealtime (UDP DRGB)
        self.mood_keeper = mood_keeper
        self.matcher = matcher          # for reading per-bucket metadata
        self.speaker = speaker          # optional SpeakerIdentifier
        # Clip enhancer — applied on save so playback is consistent.
        self.enhancer = ClipEnhancer(cfg)

        self.mode = cfg.get("mode", "hybrid")
        self.response_mode = cfg.get("response_mode", "layered")
        self.too_only = cfg.get("too_only", False)
        self.sample_rate = cfg["audio"]["sample_rate"]
        self.max_layers = cfg["playback"]["max_layers"]

        # Emotion-aware selection config
        ec = cfg.get("emotion", {})
        # "match" | "contrast" | "diverse"
        self.selection_mode = ec.get("selection_mode", "match")
        # How much of the candidate pool to keep after emotion-filtering. The
        # final layer set is RANDOM-SAMPLED from this top-K so each trigger
        # feels different even at the same emotion target. Higher = more
        # variety; lower = tighter emotional match.
        self.emotion_pool_size = ec.get("pool_size", 16)

        # Own-voice exclusion + chorus variety (see modules/chorus.py).
        sc = cfg.get("speaker", {}) or {}
        self.identify_before_response = bool(sc.get("identify_before_response", True))
        self.own_voice_threshold = float(sc.get("own_voice_threshold", 0.30))
        self.own_voice_threshold_recent = float(sc.get("own_voice_threshold_recent", 0.20))
        self.own_voice_recent_sec = float(sc.get("own_voice_recent_sec", 60.0))
        pb = cfg.get("playback", {}) or {}
        self.pitch_bands_hz = list(pb.get("chorus_pitch_bands_hz", [150.0, 210.0]) or [])
        self.replay_cooldown_sec = float(pb.get("chorus_replay_cooldown_sec", 180.0))

        # Sleep state — "jetson sleep" pauses all trigger handling except
        # the wake command; "jetson wake up" resumes. In-memory ON PURPOSE:
        # a reboot always comes back awake (the required boot default).
        # While asleep the detector and idle lights keep running and the
        # LED strip breathes in the sleep color as a visible indicator.
        self.asleep = False
        rt_cfg = cfg.get("wled", {}).get("realtime", {}) or {}
        self.sleep_color = tuple(rt_cfg.get("sleep_color", [20, 40, 140]))
        self.sleep_breath_s = float(rt_cfg.get("sleep_breath_s", 6.0))

        # Rolling save/reject counters — emitted every `_log_every` triggers
        # so a sudden spike in rejections (mic moved, threshold drift) is
        # visible in the log without grepping individual TRIGGER lines.
        self._trigger_count = 0
        self._save_count = 0
        self._reject_reasons: dict[str, int] = {}
        self._log_every = 10

    # ------------------------------------------------------------------
    # Public entry
    # ------------------------------------------------------------------

    def run(self, phrase_type: str = "ily"):
        ctx = PipelineContext(phrase_type=phrase_type)

        # Command buckets short-circuit — they're system actions, not chorus
        # triggers. No capture, no response audio, no save.
        bucket_meta = self._bucket_metadata(phrase_type)
        command = bucket_meta.get("command")

        # Sleep gate — while asleep, ONLY "jetson wake up" gets through.
        # Everything else (love phrases, monster, other commands) is dropped
        # before any capture, LED flash, or mood bookkeeping happens.
        if self.asleep and command != "wake_listening":
            logger.info("Trigger ignored — asleep [%s]", phrase_type)
            return

        if command:
            self._run_command(ctx, command)
            return

        if self.mood_keeper is not None:
            ctx.mood = self.mood_keeper.current()
            self.mood_keeper.record_trigger()

        try:
            self._stage_snapshot(ctx)
            self._stage_wake(ctx)
            self._stage_identify_listener(ctx)
            self._stage_early_respond(ctx)
            self._stage_capture(ctx)
            self._stage_analyze(ctx)
            self._stage_reconcile_phrase_type(ctx)
            # IMPORTANT: speaker embedding runs BEFORE trim so ECAPA sees
            # the full ~5s captured audio. Trimmed phrase-only clips are
            # too short (~1s) and produce unstable embeddings — see DEVLOG.
            self._stage_speaker(ctx)
            self._stage_trim_and_resave(ctx)
            self._stage_log(ctx)
            self._stage_respond_late(ctx)
            self._stage_save(ctx)
        finally:
            self._stage_fadeout(ctx)

    # ------------------------------------------------------------------
    # Command dispatch
    # ------------------------------------------------------------------

    def _run_command(self, ctx: PipelineContext, command: str):
        """Run a non-chorus system command. The detector wake gesture (LED
        flash) still fires so the user gets visible acknowledgement; then
        the command-specific handler runs."""
        logger.info("Command trigger: %s [%s]", command, ctx.phrase_type)
        try:
            self._stage_wake(ctx)
        except Exception:
            logger.exception("Command wake stage failed (continuing)")

        if command == "archive_clips":
            self._command_archive_clips(ctx)
        elif command == "restore_archives":
            self._command_restore_archives(ctx)
        elif command == "sleep_listening":
            self._command_sleep(ctx)
        elif command == "wake_listening":
            self._command_wake(ctx)
        else:
            logger.warning("Unknown command %r on bucket %s", command, ctx.phrase_type)

        # Always close out lights via the same signal-ready path so the
        # strip returns to idle.
        self._spawn_signal_ready(ctx)

    def _command_archive_clips(self, ctx: PipelineContext):
        """Archive every live clip into a timestamped subdir, clear state.
        Fallback dirs (Sandy memorial responses, etc.) are untouched."""
        try:
            counts = self.memory.archive_live_clips()
            total = sum(counts.values())
            logger.info("ARCHIVE COMMAND complete — %d clips archived: %s",
                         total, counts)
            self._command_confirmation_fx()
        except Exception:
            logger.exception("Archive command failed")

    def _command_restore_archives(self, ctx: PipelineContext):
        """Restore every archived clip back into the active pool with full
        metadata, then run the same confirmation FX so the user knows it
        landed."""
        try:
            counts = self.memory.restore_archives()
            total = sum(counts.values())
            logger.info("RESTORE COMMAND complete — %d clips restored: %s",
                         total, counts)
            self._command_confirmation_fx()
        except Exception:
            logger.exception("Restore command failed")

    def _command_sleep(self, ctx: PipelineContext):
        """Pause active listening until wake_listening. The detector keeps
        running (so 'jetson wake up' is still heard) and the strip switches
        to a slow breathing pulse in the sleep color — a visible 'asleep'
        indicator that overrides the idle preset until wake."""
        if self.asleep:
            logger.info("SLEEP COMMAND — already asleep")
            return
        self.asleep = True
        logger.info("SLEEP COMMAND — active listening paused "
                     "(say 'jetson wake up' to resume)")
        try:
            if self.wled_rt is not None:
                self.wled_rt.start_sleep_indicator(
                    color=self.sleep_color, period_s=self.sleep_breath_s)
        except Exception:
            logger.exception("Sleep indicator failed (still asleep)")

    def _command_wake(self, ctx: PipelineContext):
        """Resume active listening and return the lights to normal idle."""
        was_asleep = self.asleep
        self.asleep = False
        logger.info("WAKE COMMAND — active listening resumed%s",
                     "" if was_asleep else " (was already awake)")
        try:
            if self.wled_rt is not None:
                self.wled_rt.stop_sleep_indicator()
        except Exception:
            logger.exception("Stopping sleep indicator failed")
        if was_asleep:
            self._command_confirmation_fx()

    def _command_confirmation_fx(self):
        """Brief full-strip rainbow swirl as visual ack for command commands.
        Falls back to the layered HTTP preset if UDP isn't available."""
        try:
            if self.wled_rt is not None:
                self.wled.set_max_brightness()
                # 1.2s of full-strip rainbow, no audio dependency
                fake_audio = np.ones(int(self.sample_rate * 1.2), dtype=np.float32)
                self.wled_rt.react_to_audio(
                    fake_audio, self.sample_rate,
                    palette="rainbow",
                    update_hz=self.cfg.get("wled", {}).get("realtime", {}).get("update_hz", 30.0),
                )
                # Let it run its course (1.2s + ~0.4s fade)
                time.sleep(1.6)
            else:
                self.wled.layered()
                time.sleep(0.8)
        except Exception:
            logger.exception("Command confirmation FX failed")

    # ------------------------------------------------------------------
    # Stages
    # ------------------------------------------------------------------

    def _stage_snapshot(self, ctx: PipelineContext):
        """Snapshot pre-buffer immediately. Critical: no blocking call before this."""
        ctx.pre_audio = self.audio_input.get_pre_buffer()

    def _stage_wake(self, ctx: PipelineContext):
        """Fire WLED acknowledge. Best-effort, non-blocking."""
        try:
            if self.wled_rt is not None:
                self.wled_rt.flash((255, 255, 255), hold_ms=80, fade_ms=180)
            else:
                self.wled.flash()
            self.wled.wake_neutral()
        except Exception:
            logger.exception("WLED wake stage failed (continuing)")

    def _stage_identify_listener(self, ctx: PipelineContext):
        """Embed the phrase that was just spoken, before any voice plays.

        The pre-buffer already holds the visitor's "I love you", so ECAPA can
        tell us who is standing at the mirror right now. The chorus uses this
        to leave that person's saved clips out. If the encoder is off or
        fails, the chorus falls back to the time-only guard (skip anyone
        saved in the last ``own_voice_recent_sec`` seconds).
        """
        if not self.identify_before_response:
            return
        if self.speaker is None or not getattr(self.speaker, "enabled", False):
            return
        audio = ctx.pre_audio
        if audio is None or len(audio) < int(0.5 * self.sample_rate):
            return
        try:
            t0 = time.time()
            ctx.listener_embedding = self.speaker.embed(audio, self.sample_rate)
            logger.info("Listener identified from pre-buffer in %.0f ms",
                         (time.time() - t0) * 1000.0)
        except Exception:
            logger.exception("Listener embedding failed — using time-only own-voice guard")
            ctx.listener_embedding = None

    def _own_voice_kwargs(self, ctx: PipelineContext, entries) -> dict:
        return dict(
            listener_embedding=ctx.listener_embedding,
            own_voice_threshold=self.own_voice_threshold,
            own_voice_threshold_recent=self.own_voice_threshold_recent,
            recent_paths=chorus.recent_clip_paths(entries, self.own_voice_recent_sec),
            pitch_bands_hz=self.pitch_bands_hz,
            replay_cooldown_sec=self.replay_cooldown_sec,
        )

    def _stage_early_respond(self, ctx: PipelineContext):
        """If memory has clips, start playback now in parallel with capture.

        Selection is RANDOM (random.sample) from the candidate pool — same
        emotion target won't produce the same chorus twice.
        """
        # Check if this bucket has a special policy (e.g. Sandy: response only,
        # no layering, only specific files)
        bucket_meta = self._bucket_metadata(ctx.phrase_type)
        response_files_only = bucket_meta.get("response_files_only", False)

        has_existing = self.memory.has_live_clips() or (
            self.mode in ("fallback", "hybrid") and self.memory.get_fallback_clips(ctx.phrase_type)
        )
        if response_files_only:
            # Only use this bucket's fallback files. No layering, single random pick.
            fb = self.memory.get_fallback_clips(ctx.phrase_type)
            if not fb:
                logger.warning("Bucket %s is response_files_only but has no fallbacks", ctx.phrase_type)
                return
            pick = random.choice(fb)
            ctx.responded_early = True
            ctx.response_paths = [pick]
            logger.info("Response (early, %s files-only): SINGLE → %s", ctx.phrase_type, pick)
            self.wled.intimate()
            self._react_and_play_file(pick, valence=0.0, arousal=0.5)
            self._spawn_signal_ready(ctx)
            return

        if not has_existing:
            return

        live_entries, fallback_paths = self._gather_split(ctx.phrase_type)
        all_paths_count = len(live_entries) + len(fallback_paths)
        if all_paths_count == 0:
            return

        # Chorus size is fixed by config (recent + random); mood no longer
        # shrinks the layer count. max_layers is still the absolute ceiling.
        layers_cap = min(self.max_layers, all_paths_count)

        ctx.responded_early = True

        if self.response_mode == "single" or layers_cap == 1:
            # Single-pick path: prefer the highest-quality clip from the
            # most-recent distinct speaker. Fall back to fallbacks if no
            # live clip clears the quality floor.
            min_q = self.cfg["playback"].get("layered_min_quality", 0.0)
            pinned_paths, _, _ = self._build_layered_picks(
                live_entries, [], recent_n=1, random_n=0,
                max_layers=1, min_q=min_q,
                **self._own_voice_kwargs(ctx, live_entries),
            )
            if pinned_paths:
                pick = pinned_paths[0]
            elif fallback_paths:
                pick = random.choice(fallback_paths)
            else:
                # Every live voice is the listener's own: stay silent rather
                # than play them back to themselves.
                logger.info("Response (early): skipped — only the listener's own voice in the pool")
                ctx.responded_early = False
                return
            logger.info("Response (early): SINGLE → %s", pick)
            self.wled.intimate()
            self._react_and_play_file(pick, valence=0.0, arousal=0.5)
            ctx.response_paths = [pick]
        else:
            # Speaker-dedup chorus:
            #   - First `recent_n` slots: most-recent DISTINCT speakers,
            #     deterministic. Per speaker we play their best-quality clip.
            #   - Next `random_n` slots: uniform random sample of OTHER
            #     distinct speakers; again best-quality per speaker.
            #   - Fallbacks top-up only if live speakers can't fill the budget.
            # See _build_layered_picks for the full rule.
            recent_n = self.cfg["playback"].get("layered_recent_count", 3)
            random_n = self.cfg["playback"].get("layered_random_count", 5)
            min_q = self.cfg["playback"].get("layered_min_quality", 0.0)
            dedup_thr = self.cfg["playback"].get("chorus_dedup_threshold", 0.0)
            pinned_paths, sampled_paths, info = self._build_layered_picks(
                live_entries, fallback_paths,
                recent_n=recent_n, random_n=random_n,
                max_layers=layers_cap, min_q=min_q,
                chorus_dedup_threshold=dedup_thr,
                **self._own_voice_kwargs(ctx, live_entries),
            )
            picks = sampled_paths + pinned_paths   # pinned at end → loudest

            clips = []
            kept_paths = []
            for p in picks:
                try:
                    data, _ = sf.read(p, dtype="int16")
                    clips.append(data)
                    kept_paths.append(p)
                except Exception:
                    logger.warning("Could not read clip: %s", p)
            if not clips:
                ctx.responded_early = False
                return
            if len(clips) == 1:
                logger.info("Response (early): SINGLE (sparse pool) → %s", kept_paths[0])
                self.wled.intimate()
                self._react_and_play_file(kept_paths[0], 0.0, 0.5)
            else:
                logger.info(
                    "Response (early): LAYERED %d clips [%d pinned-recent + %d random "
                    "from %d distinct speakers, dropped %d below min_q=%.2f, "
                    "centroid-dedup rejected %d (cos≥%.2f), own voice left out: %d "
                    "speaker(s)/%d clip(s) [listener %s], pitch bands %s]: %s",
                    len(clips), info["pinned_count"], info["sampled_count"],
                    info["distinct_speakers"], info["dropped_low_q"], min_q,
                    info["embedding_rejects"], dedup_thr,
                    info["own_voice_speakers"], info["own_voice_clips"],
                    "identified" if info["listener_identified"] else "time-guard",
                    info["pitch_bands"],
                    [p.split("/")[-1] for p in kept_paths])
                self.wled.layered()
                mixed = layer_clips(clips, self.sample_rate,
                                     self._mood_modulated_playback_cfg(ctx))
                # Layered chorus uses the rainbow palette — full-spectrum
                # band drifting along the strip, brightness following audio.
                # Matches the celebratory feel of the WLED preset 4.
                self._react_and_play_array(mixed, 0.0, 0.5, palette="rainbow")
            ctx.response_paths = kept_paths

        self.memory.mark_played(ctx.response_paths)
        self._spawn_signal_ready(ctx)

    def _stage_capture(self, ctx: PipelineContext):
        clip, clip_path = self.recorder.capture_clip_with_pre(
            ctx.pre_audio, self.audio_input, phrase_type=ctx.phrase_type)
        ctx.clip = clip
        ctx.clip_path = clip_path
        logger.info("Clip captured: %d samples (%.2fs) → %s",
                     len(clip), len(clip) / self.sample_rate if len(clip) else 0,
                     clip_path)

    def _stage_analyze(self, ctx: PipelineContext):
        if len(ctx.clip) > 0:
            ctx.report = self.quality.analyze(ctx.clip, self.sample_rate)
        else:
            r = QualityReport()
            r.is_usable = False
            r.reject_reasons = ["no_audio"]
            ctx.report = r
            logger.warning("No audio captured — using dummy report")

    def _stage_reconcile_phrase_type(self, ctx: PipelineContext):
        """Reconcile detector-hint phrase_type with what the transcript actually
        showed. The transcript is more authoritative: it sees the whole clip and
        knows whether the user said 'too', or named Sandy. When the bucket
        changes, also relocate the captured clip into the new bucket's live
        dir so trim_and_resave (and final memory entry) point at the right
        folder — otherwise an ily_sandy clip ends up in audio/live/i_love_you/."""
        if not ctx.report:
            return
        new_type = None
        if ctx.report.matched_bucket and ctx.report.matched_bucket != ctx.phrase_type:
            new_type = ctx.report.matched_bucket
        elif ctx.report.has_too and ctx.phrase_type != "ily_too":
            new_type = "ily_too"
        if new_type is None:
            return

        old_type = ctx.phrase_type
        logger.info("Reconcile phrase_type: detector=%s → transcript=%s",
                     old_type, new_type)
        ctx.phrase_type = new_type

        if not ctx.clip_path:
            return
        try:
            new_dir = self.memory.bucket_live_dir(new_type)
        except Exception:
            return
        if not new_dir:
            return
        old_filename = os.path.basename(ctx.clip_path)
        # Recorder names files "<phrase_type>_<timestamp>.wav" (see
        # modules/recorder.py:save_clip). Swap the prefix so the file
        # name stays consistent with the bucket it now belongs to.
        if old_filename.startswith(f"{old_type}_"):
            new_filename = f"{new_type}_" + old_filename[len(old_type) + 1:]
        else:
            new_filename = old_filename
        new_path = os.path.join(new_dir, new_filename)
        if os.path.abspath(new_path) == os.path.abspath(ctx.clip_path):
            return
        try:
            os.makedirs(new_dir, exist_ok=True)
            os.rename(ctx.clip_path, new_path)
            logger.info("Reconcile clip path: %s → %s",
                         ctx.clip_path, new_path)
            ctx.clip_path = new_path
        except Exception:
            logger.exception("Could not relocate clip to reconciled bucket dir")

    def _stage_trim_and_resave(self, ctx: PipelineContext):
        if len(ctx.clip) == 0 or ctx.report is None:
            return
        if not ctx.report.has_phrase:
            logger.warning("Phrase not found in recording — will not save")
            return
        # 1. Trim to phrase span
        trimmed = self.quality.trim_to_phrase(ctx.clip, self.sample_rate, ctx.report)
        if len(trimmed) == 0:
            return
        ctx.clip = trimmed

        # 2. Enhance (denoise + loudness normalize + compress + de-ess)
        #    so this clip blends with the chorus instead of standing out.
        try:
            enhanced, metrics = self.enhancer.enhance(trimmed, self.sample_rate)
            # Use the enhanced version for both playback and on-disk save
            ctx.clip = enhanced
            # Annotate the report with measured-after metrics (overwrite the
            # pre-enhancement SNR / spectral tilt readings).
            if ctx.report is not None:
                ctx.report.snr_db = metrics.snr_db_after
                ctx.report.spectral_centroid_hz = metrics.spectral_centroid_hz
                ctx.report.spectral_tilt_db_per_khz = metrics.spectral_tilt_db_per_khz
        except Exception:
            logger.exception("Clip enhancement failed — falling back to raw trimmed audio")

        # 3. Save the (trimmed + enhanced) clip back to its path
        if ctx.clip_path:
            self.recorder.save_clip(ctx.clip, ctx.clip_path)
            logger.info("Trimmed+Enhanced [%s] → %s (%.2fs)",
                         ctx.phrase_type, ctx.clip_path,
                         len(ctx.clip) / self.sample_rate)

    def _stage_log(self, ctx: PipelineContext):
        if ctx.report is None:
            return
        r = ctx.report
        e: EmotionReport = r.emotion
        logger.info(
            "TRIGGER | type=%s | time=%s | clip=%s | rms=%.4f peak=%.4f clip_ratio=%.4f "
            "dur=%.2fs | score=%.2f intimate=%s strong=%s usable=%s too=%s | "
            "emo=%s V=%+.2f A=%.2f D=%.2f | reasons=%s",
            ctx.phrase_type, ctx.trigger_time.isoformat(), ctx.clip_path,
            r.rms, r.peak, r.clipping_ratio, r.duration_sec, r.score,
            r.is_intimate, r.is_strong, r.is_usable, r.has_too,
            e.label, e.valence, e.arousal, e.dominance,
            r.reject_reasons,
        )

    def _stage_respond_late(self, ctx: PipelineContext):
        """Respond now if we didn't earlier (no prior clips in memory)."""
        if ctx.responded_early or ctx.report is None:
            return
        r = ctx.report
        if not r.has_phrase:
            logger.info("No phrase detected — rejecting")
            self.wled.reject()
            return
        if self.quality.should_use_fallback(r) and self.mode != "live":
            self._respond_fallback(ctx)
            return
        if self.response_mode == "single" or r.is_intimate:
            self._respond_intimate(ctx)
        else:
            self._respond_layered(ctx)

    def _stage_speaker(self, ctx: PipelineContext):
        """Compute the speaker embedding for the captured clip and assign a
        speaker_id by matching against existing speaker centroids. Runs on
        the FULL captured audio (pre-trim, pre-enhance) so ECAPA gets the
        ~5s of context it needs for stable embeddings. Skipped if the
        identifier isn't wired, the clip will be rejected anyway, or the
        clip's bucket doesn't persist user recordings (no benefit)."""
        if self.speaker is None or not self.speaker.enabled:
            return
        if ctx.report is None or not self.quality.should_save(ctx.report):
            return
        if not self.memory.bucket_allows_save(ctx.phrase_type):
            return
        if len(ctx.clip) == 0:
            return
        try:
            emb = self.speaker.embed(ctx.clip, self.sample_rate)
            sid, sim = self.speaker.assign(emb, self.memory.speaker_centroids(),
                                           anchor_path=ctx.clip_path)
            ctx.speaker_id = sid
            ctx.speaker_embedding = emb.tolist()
            logger.info("Speaker: %s (cos=%.2f) for %s",
                         sid, sim, ctx.clip_path)
        except Exception:
            logger.exception("Speaker embedding failed — saving clip without id")

    def _stage_save(self, ctx: PipelineContext):
        if not ctx.clip_path or ctx.report is None:
            return
        # Respect per-bucket save policy (e.g. Sandy bucket: never save user recordings)
        if not self.memory.bucket_allows_save(ctx.phrase_type):
            logger.info("Clip NOT SAVED [%s] — bucket policy save_user_recordings=false",
                         ctx.phrase_type)
            self._record_reject(ctx.phrase_type, "bucket_no_save")
            return
        if not self.quality.should_save(ctx.report) or self.mode == "fallback":
            logger.info("Clip REJECTED [%s] (score=%.2f, reasons=%s)",
                         ctx.phrase_type, ctx.report.score, ctx.report.reject_reasons)
            for reason in (ctx.report.reject_reasons or ["unknown"]):
                self._record_reject(ctx.phrase_type, reason)
            return
        r = ctx.report
        e = r.emotion
        pitch_hz = 0.0
        try:
            pitch_hz = chorus.estimate_voice_pitch(ctx.clip, self.sample_rate)
        except Exception:
            logger.exception("Pitch estimate failed (saving without it)")
        self.memory.add_clip(
            path=ctx.clip_path,
            timestamp=ctx.trigger_time.isoformat(),
            rms=r.rms,
            score=r.score,
            duration_sec=r.duration_sec,
            is_intimate=r.is_intimate,
            phrase_type=ctx.phrase_type,
            valence=e.valence,
            arousal=e.arousal,
            dominance=e.dominance,
            emotion_label=e.label,
            speaker_id=ctx.speaker_id,
            speaker_embedding=ctx.speaker_embedding,
            pitch_hz=pitch_hz,
        )
        logger.info("Clip SAVED [%s] → %s (score=%.2f, emo=%s, spk=%s)",
                     ctx.phrase_type, ctx.clip_path, r.score, e.label,
                     ctx.speaker_id or "?")
        self._record_save(ctx.phrase_type)

    def _record_save(self, phrase_type: str):
        self._trigger_count += 1
        self._save_count += 1
        self._maybe_emit_heartbeat()

    def _record_reject(self, phrase_type: str, reason: str):
        self._trigger_count += 1
        self._reject_reasons[reason] = self._reject_reasons.get(reason, 0) + 1
        self._maybe_emit_heartbeat()

    def _maybe_emit_heartbeat(self):
        if self._log_every <= 0 or self._trigger_count % self._log_every != 0:
            return
        n = self._trigger_count
        saved = self._save_count
        rejected = n - saved
        # Sort reasons by frequency for the headline
        reasons_sorted = sorted(self._reject_reasons.items(),
                                 key=lambda kv: -kv[1])
        reasons_str = ", ".join(f"{r}={c}" for r, c in reasons_sorted) or "-"
        save_pct = (saved / n * 100.0) if n else 0.0
        logger.info(
            "Trigger heartbeat (last %d total): %d saved (%.0f%%), %d rejected. "
            "Reasons: %s",
            n, saved, save_pct, rejected, reasons_str,
        )

    def _stage_fadeout(self, ctx: PipelineContext):
        # If signal_ready already kicked off the lights-to-idle transition
        # right after playback, don't re-fire the animation here at end of
        # pipeline (would visibly flash). Just be a safety net for paths
        # that never produced playback (no clips, rejected, etc.).
        if ctx.signal_ready_fired:
            return
        try:
            time.sleep(1.0)
            self.wled.fade_out()
            time.sleep(2.0)
            self.wled.idle()
            if self.wled_rt is not None:
                self.wled_rt.stop_reacting()
        except Exception:
            logger.exception("Fadeout stage failed")

    def _spawn_signal_ready(self, ctx: PipelineContext):
        """Schedule the visual 'mic is hot again' cue. Sleeps mute_cooldown
        (the same window the wake detector uses to ignore speaker bleed),
        then fades the lights down to the idle preset. Runs in a daemon
        thread so the rest of the pipeline (capture, save) keeps moving."""
        if ctx.signal_ready_fired:
            return
        ctx.signal_ready_fired = True
        cooldown = self.cfg.get("vosk", {}).get("mute_cooldown_sec", 0.6)

        def _go():
            try:
                time.sleep(cooldown)
                if self.wled_rt is not None:
                    try:
                        self.wled_rt.stop_reacting()
                    except Exception:
                        pass
                try:
                    self.wled.fade_out()
                except Exception:
                    pass
                # fade_out is a short transition preset; give it a beat
                # before snapping to the idle preset.
                time.sleep(0.4)
                try:
                    self.wled.idle()
                except Exception:
                    pass
            except Exception:
                logger.exception("Signal-ready transition failed")

        threading.Thread(target=_go, daemon=True).start()

    # ------------------------------------------------------------------
    # Late-response strategies (informed by analysis + emotion)
    # ------------------------------------------------------------------

    def _respond_intimate(self, ctx: PipelineContext):
        r = ctx.report
        e = r.emotion
        logger.info("Response: INTIMATE [%s] V=%+.2f A=%.2f", e.label, e.valence, e.arousal)
        self.wled.intimate()
        path = self._pick_intimate_path(ctx)
        if path:
            self._react_and_play_file(path, e.valence, e.arousal)
            self.memory.mark_played([path])
            self._spawn_signal_ready(ctx)
        elif len(ctx.clip) > 0 and self.cfg["playback"].get("echo_own_voice_when_alone", False):
            # Off by default: with no other voice saved yet, this would play
            # the visitor's own phrase straight back to them.
            from modules.effects import apply_volume, fade_in, fade_out
            soft = normalize_audio(ctx.clip)
            soft = apply_volume(soft, 0.5)
            soft = fade_in(soft, int(0.2 * self.sample_rate))
            soft = fade_out(soft, int(0.3 * self.sample_rate))
            self._react_and_play_array(soft, e.valence, e.arousal)
            self._spawn_signal_ready(ctx)
        else:
            logger.info("Response: no other voice to play yet — lights only")
            self._spawn_signal_ready(ctx)

    def _respond_layered(self, ctx: PipelineContext):
        r = ctx.report
        e = r.emotion
        logger.info("Response: LAYERED [%s] V=%+.2f A=%.2f", e.label, e.valence, e.arousal)
        self.wled.layered()

        # Chorus size is the absolute ceiling; mood drives pace + reverb
        # downstream but not layer count anymore.
        n = self.max_layers

        # Build the same speaker-dedup chorus the early-response path uses.
        # When the bucket is non-default, only that bucket's clips count;
        # plain "ily" stays a catch-all minus isolated buckets — see
        # _gather_split for the full rule.
        live_entries, fallback_paths = self._gather_split(ctx.phrase_type)
        recent_n = self.cfg["playback"].get("layered_recent_count", 3)
        random_n = self.cfg["playback"].get("layered_random_count", 5)
        min_q = self.cfg["playback"].get("layered_min_quality", 0.0)
        dedup_thr = self.cfg["playback"].get("chorus_dedup_threshold", 0.0)
        pinned_paths, sampled_paths, info = self._build_layered_picks(
            live_entries, fallback_paths,
            recent_n=recent_n, random_n=random_n,
            max_layers=n, min_q=min_q,
            chorus_dedup_threshold=dedup_thr,
            **self._own_voice_kwargs(ctx, live_entries),
        )
        picks = sampled_paths + pinned_paths  # pinned at end → loudest

        clips_to_layer = []
        chosen_paths = []
        for p in picks:
            try:
                data, _ = sf.read(p, dtype="int16")
                clips_to_layer.append(data)
                chosen_paths.append(p)
            except Exception:
                logger.warning("Could not read clip: %s", p)

        # The user's just-spoken phrase (ctx.clip) is intentionally NOT
        # appended here — it gets saved at end-of-pipeline and shows up in
        # the NEXT trigger's response (via layered_recent_count). Including
        # it now would echo the speaker back to themselves, which feels
        # like a delay-line rather than a chorus.

        if not clips_to_layer:
            logger.warning("No clips available for layered response")
            self.wled.reject()
            return

        logger.info(
            "Layered picks: %d clips [%d pinned-recent + %d random from %d distinct "
            "speakers, dropped %d below min_q=%.2f, centroid-dedup rejected %d (cos≥%.2f), "
            "own voice left out: %d speaker(s), pitch bands %s]: %s",
            len(chosen_paths), info["pinned_count"], info["sampled_count"],
            info["distinct_speakers"], info["dropped_low_q"], min_q,
            info["embedding_rejects"], dedup_thr,
            info["own_voice_speakers"], info["pitch_bands"],
            [p.split("/")[-1] for p in chosen_paths])

        mixed = layer_clips(clips_to_layer, self.sample_rate,
                             self._mood_modulated_playback_cfg(ctx))
        # Late-respond layered also uses rainbow — same chorus semantics.
        self._react_and_play_array(mixed, e.valence, e.arousal, palette="rainbow")
        if chosen_paths:
            self.memory.mark_played(chosen_paths)
        self._spawn_signal_ready(ctx)

    def _respond_fallback(self, ctx: PipelineContext):
        logger.info("Response: FALLBACK [%s] (score=%.2f)",
                     ctx.phrase_type, ctx.report.score if ctx.report else 0.0)
        self.wled.reject()
        # Stay inside the matched bucket — never pull ily fallbacks for a
        # monster trigger and vice versa.
        fb = self.memory.get_fallback_clips(ctx.phrase_type)
        if fb:
            self.playback.play_file(random.choice(fb))
            self._spawn_signal_ready(ctx)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _gather_response_paths(self, phrase_type: str = "ily") -> list[str]:
        """Convenience: live + fallback flattened (used by callers that don't
        care about the split). Layered playback uses _gather_split() instead
        so it can guarantee the most-recent live clips in every chorus and
        weight by quality."""
        live_entries, fallback = self._gather_split(phrase_type)
        return [e.path for e in live_entries] + fallback

    def _gather_split(self, phrase_type: str = "ily") -> tuple[list[ClipEntry], list[str]]:
        """Return (live_entries, fallback_paths). live_entries are full
        ClipEntry objects in chronological order — newest at the end — so
        callers can pin the most-recent voices AND access per-clip quality
        for weighted selection.

        For specific buckets (ily_too, monster, ily_sandy, ...) we ONLY draw
        from that bucket's own pool. The default ily bucket is broader but
        excludes isolated buckets (monster, etc.) so cross-fire is impossible.
        """
        live: list[ClipEntry] = []
        fallback: list[str] = []

        if self.response_mode == "single" and self.too_only:
            if self.mode in ("live", "hybrid"):
                live.extend(self.memory.get_clips_by_type("ily_too"))
            if self.mode in ("fallback", "hybrid"):
                fallback.extend(self.memory.get_fallback_clips("ily_too"))
            return live, fallback

        if phrase_type not in ("ily",):
            if self.mode in ("live", "hybrid"):
                live.extend(self.memory.get_clips_by_type(phrase_type))
            if self.mode in ("fallback", "hybrid"):
                fallback.extend(self.memory.get_fallback_clips(phrase_type))
            return live, fallback

        # Default ily bucket — pool is STRICTLY clips saved with
        # phrase_type=="ily". We used to fold in non-isolated buckets
        # (e.g. ily_too) here, but those carry their own trailing word
        # ("too") past "you" — which played in an ily chorus sounds like
        # "I love you sa…". Strict-only keeps the chorus clean.
        if self.mode in ("live", "hybrid") and self.memory.has_live_clips():
            live.extend(self.memory.get_clips_by_type("ily"))
        if self.mode in ("fallback", "hybrid"):
            fallback.extend(self.memory.get_fallback_clips("ily"))
        return live, fallback

    def _build_layered_picks(self, live_entries: list[ClipEntry],
                              fallback_paths: list[str],
                              recent_n: int, random_n: int,
                              max_layers: int, min_q: float,
                              chorus_dedup_threshold: float = 0.0,
                              **kwargs,
                              ) -> tuple[list[str], list[str], dict]:
        """Build the layered chorus. Rules live in modules/chorus.py:
        own-voice exclusion, one clip per speaker with centroid dedup,
        most-recent OTHER speakers pinned, pitch-stratified random tail,
        replay cooldown, fallback top-up."""
        return chorus.build_layered_picks(
            live_entries, fallback_paths,
            recent_n=recent_n, random_n=random_n,
            max_layers=max_layers, min_q=min_q,
            chorus_dedup_threshold=chorus_dedup_threshold,
            **kwargs,
        )

    def _weighted_sample(self, items: list, weights: list[float], k: int) -> list:
        """Weighted sample without replacement (Efraimidis-Spirakis). Each
        item gets key = u^(1/weight); top-k by key are returned. O(n)."""
        if not items or k <= 0:
            return []
        if k >= len(items):
            shuffled = list(zip(items, weights))
            random.shuffle(shuffled)
            return [it for it, _ in shuffled]
        keyed = []
        for it, w in zip(items, weights):
            w = max(float(w), 1e-9)
            u = random.random() or 1e-9
            key = u ** (1.0 / w)
            keyed.append((key, it))
        keyed.sort(reverse=True, key=lambda x: x[0])
        return [it for _, it in keyed[:k]]

    def _isolated_phrase_types(self) -> set[str]:
        """Bucket ids that should never be mixed into the default ily pool.
        Empty set if the matcher isn't wired or no isolated buckets exist."""
        if self.matcher is None:
            return set()
        return self.matcher.isolated_bucket_ids()

    def _bucket_metadata(self, phrase_type: str) -> dict:
        """Return per-bucket metadata dict (response_files_only, etc.).
        Empty if matcher not provided or bucket not known."""
        if self.matcher is None:
            return {}
        b = self.matcher.get_bucket(phrase_type)
        return (getattr(b, "metadata", {}) or {}) if b else {}

    def _pick_intimate_path(self, ctx: PipelineContext) -> str | None:
        """For intimate response, build an emotion-matched pool and pick
        randomly within it so the same speaker gets variety across triggers."""
        e = ctx.report.emotion if ctx.report else None
        bucket = ctx.phrase_type
        bucket_filter = bucket if bucket not in ("ily",) else None
        own_paths = self._own_voice_paths(ctx)
        if e is not None and self.memory.has_live_clips():
            pool = self.memory.pick_by_emotion(
                e.valence, e.arousal,
                n=min(self.emotion_pool_size, max(4, self.max_layers)),
                mode="match",
                phrase_type=bucket_filter,
            )
            pool = [c for c in pool if c.path not in own_paths]
            if pool:
                return random.choice(pool).path
        if self.memory.has_live_clips():
            # Random recent clip — must respect bucket isolation. For an
            # isolated bucket (monster, ...) only its own clips count; for
            # the ily catch-all, exclude any isolated bucket's clips.
            recent = self.memory.get_recent_clips(min(self.emotion_pool_size, 16))
            isolated = self._isolated_phrase_types()
            if bucket_filter is not None:
                recent = [c for c in recent if c.phrase_type == bucket_filter]
            else:
                recent = [c for c in recent if c.phrase_type not in isolated]
            recent = [c for c in recent if c.path not in own_paths]
            if recent:
                return random.choice(recent).path
        fb = self.memory.get_fallback_clips(bucket)
        if fb:
            return random.choice(fb)
        return None

    def _own_voice_paths(self, ctx: PipelineContext) -> set[str]:
        """Paths of every saved clip that belongs to the current listener."""
        entries = list(self.memory.clips)
        groups: dict[str, list[ClipEntry]] = {}
        for i, c in enumerate(entries):
            groups.setdefault(c.speaker_id or f"__nospk_{i}", []).append(c)
        own = chorus.own_voice_groups(
            groups, ctx.listener_embedding,
            self.own_voice_threshold, self.own_voice_threshold_recent,
            chorus.recent_clip_paths(entries, self.own_voice_recent_sec),
        )
        return {c.path for k in own for c in groups[k]}

    def _react_and_play_file(self, path: str, valence: float, arousal: float,
                              palette: str = "emotion"):
        try:
            data, file_sr = sf.read(path, dtype="float32")
            self._start_lighting_react(data, file_sr, valence, arousal, palette)
            self.playback.play_file(path)
        finally:
            self._stop_lighting_react()

    def _react_and_play_array(self, audio: np.ndarray, valence: float, arousal: float,
                               palette: str = "emotion"):
        try:
            self._start_lighting_react(audio, self.sample_rate, valence, arousal, palette)
            self.playback.play_array(audio, self.sample_rate)
        finally:
            self._stop_lighting_react()

    def _start_lighting_react(self, audio: np.ndarray, sr: int,
                              valence: float, arousal: float,
                              palette: str = "emotion"):
        if self.wled_rt is not None:
            # CRITICAL: WLED's master brightness applies on top of UDP DRGB
            # frames. The fade_out preset drops bri to ~5/255, so without
            # this reset the next chorus paints at ~2% perceived brightness.
            try:
                self.wled.set_max_brightness()
            except Exception:
                pass
            # 30Hz matches WLED-Gledopto's hardware paint ceiling on 210 LEDs
            # (probed 2026-05-14: strip runs at ~44 fps max even when fed faster).
            update_hz = self.cfg.get("wled", {}).get("realtime", {}).get("update_hz", 30.0)
            self.wled_rt.react_to_audio(audio, sr,
                                         valence=valence, arousal=arousal,
                                         palette=palette,
                                         update_hz=update_hz)
        else:
            self.wled.react_to_audio(audio, sr)

    def _stop_lighting_react(self):
        if self.wled_rt is not None:
            self.wled_rt.stop_reacting()
        else:
            self.wled.stop_reacting()

    def _mood_modulated_playback_cfg(self, ctx: PipelineContext) -> dict:
        """Return a playback cfg dict with mood-driven tweaks layered on top."""
        cfg = dict(self.cfg["playback"])
        if ctx.mood is None:
            return cfg
        m = ctx.mood
        # Slower pace at night (deeper, more deliberate layering)
        cfg["layer_delay_sec"] = cfg.get("layer_delay_sec", 0.35) * m.pace
        # More intimacy → less reverb mix (closer voices)
        if "reverb_decay" in cfg:
            cfg["reverb_decay"] = max(0.05, cfg["reverb_decay"] * (1.2 - 0.5 * m.intimacy))
        return cfg
