"""
Chorus selection — which saved voices answer a trigger.

Pure numpy, no audio I/O, so it can be unit-tested and simulated over
thousands of triggers without the mic, the speaker encoder or soundfile.

Three rules shape every chorus:

1. **Never echo the listener back to themselves.** Before the chorus is
   built, the pipeline embeds the pre-buffer (the phrase the visitor just
   said) with ECAPA. Any saved speaker whose centroid, or any of whose
   clips, sits at or above ``own_voice_threshold`` cosine to that embedding
   is dropped from the whole response — pinned slots, random tail, the
   relaxed second pass and the single-voice path. Clips saved in the last
   ``own_voice_recent_sec`` seconds get a looser bar
   (``own_voice_threshold_recent``) because a voice heard a minute ago is
   much more likely to be the person still standing at the mirror. When no
   embedding is available (speaker model off or failed) every speaker with
   a clip in that recent window is dropped instead.

2. **One clip per person, no near-duplicates.** Unchanged from V2.1: the
   chorus is built per speaker cluster, with a centroid-cosine dedup at
   ``chorus_dedup_threshold``.

3. **A spread of voices.** The random tail is stratified across pitch
   bands (``pitch_bands_hz``, by default under 150 Hz, 150 to 210 Hz and
   over 210 Hz: roughly lower, middle and higher voices) so a chorus does
   not come out as eight similar voices when the pool has range. Within a
   band, speakers heard within ``replay_cooldown_sec`` go to the back of
   the queue so the crowd rotates across visits instead of repeating the
   same favourites.
"""

from __future__ import annotations

import random
from datetime import datetime
from typing import Iterable, Optional, Sequence

import numpy as np


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------

def _unit(v) -> Optional[np.ndarray]:
    if v is None:
        return None
    a = np.asarray(v, dtype=np.float32)
    if a.size == 0:
        return None
    n = float(np.linalg.norm(a))
    if n < 1e-9:
        return None
    return a / n


def parse_ts(ts: str) -> Optional[float]:
    """ClipEntry.timestamp (isoformat) → epoch seconds, None if unparseable."""
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts).timestamp()
    except (TypeError, ValueError):
        return None


def pitch_band(pitch_hz: float, bands_hz: Sequence[float] | None) -> int:
    """Index of the pitch band a voice falls in. -1 means unknown pitch."""
    if not pitch_hz or pitch_hz <= 0 or not bands_hz:
        return -1
    for i, edge in enumerate(sorted(bands_hz)):
        if pitch_hz < edge:
            return i
    return len(bands_hz)


def estimate_voice_pitch(audio: np.ndarray, sample_rate: int,
                         f_min: float = 70.0, f_max: float = 400.0) -> float:
    """Median fundamental frequency of the voiced part of a clip, in Hz.

    Median rather than mean so a few octave errors or a laugh at the end do
    not move a speaker into another band. Returns 0.0 when the clip has too
    little voiced audio to say.
    """
    if audio is None or len(audio) == 0:
        return 0.0
    if audio.dtype == np.int16:
        x = audio.astype(np.float32) / 32768.0
    else:
        x = audio.astype(np.float32)
    if x.ndim == 2:
        x = x.mean(axis=1)
    sr = int(sample_rate)
    frame_len = int(0.04 * sr)
    hop = int(0.02 * sr)
    if frame_len <= 0 or len(x) < frame_len * 4:
        return 0.0
    n_frames = 1 + (len(x) - frame_len) // hop
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n_frames, frame_len),
        strides=(x.strides[0] * hop, x.strides[0]), writeable=False,
    )
    energy = np.sqrt(np.mean(frames * frames, axis=1))
    if energy.max() <= 1e-5:
        return 0.0
    # Voiced = the louder half of frames above a small absolute floor.
    voiced = (energy >= max(np.percentile(energy, 50), 1e-4))
    if int(voiced.sum()) < 3:
        return 0.0
    min_lag = max(1, int(sr / f_max))
    max_lag = min(frame_len - 1, int(sr / f_min))
    pitches = []
    for seg in frames[voiced]:
        seg = seg - seg.mean()
        ac = np.correlate(seg, seg, mode="full")[frame_len - 1:]
        if ac[0] <= 1e-8 or max_lag <= min_lag + 2:
            continue
        search = ac[min_lag:max_lag]
        k = int(np.argmax(search))
        if search[k] / (ac[0] + 1e-8) > 0.35:
            pitches.append(sr / (k + min_lag))
    if len(pitches) < 3:
        return 0.0
    return float(np.median(pitches))


# ----------------------------------------------------------------------
# Own-voice exclusion
# ----------------------------------------------------------------------

def own_voice_groups(groups: dict, listener_embedding,
                     threshold: float, threshold_recent: float,
                     recent_paths: set[str]) -> set:
    """Return the group keys (speaker ids) that belong to the listener.

    ``groups`` maps a group key to its list of ClipEntry. A group is the
    listener if its centroid, or any single clip, clears the threshold. Clips
    in ``recent_paths`` are judged against ``threshold_recent``. With no
    listener embedding, any group holding a recent clip is treated as the
    listener (time-only guard).
    """
    listener = _unit(listener_embedding)
    loose = min(threshold, threshold_recent)
    out: set = set()
    for key, clips in groups.items():
        has_recent = any(c.path in recent_paths for c in clips)
        pairs = [(c, _unit(c.speaker_embedding)) for c in clips]
        embs = [e for _, e in pairs if e is not None]
        if listener is None or not embs:
            # Nothing to compare by: only the time guard can decide.
            if has_recent:
                out.add(key)
            continue
        # Any single clip close enough to the listener.
        if any(e is not None and float(np.dot(listener, e)) >=
               (loose if c.path in recent_paths else threshold)
               for c, e in pairs):
            out.add(key)
            continue
        # The speaker's centroid close enough to the listener.
        centroid = _unit(np.mean(np.stack(embs), axis=0))
        if centroid is not None and float(np.dot(listener, centroid)) >= \
                (loose if has_recent else threshold):
            out.add(key)
    return out


def recent_clip_paths(entries: Iterable, window_sec: float,
                      now: Optional[float] = None) -> set[str]:
    """Paths of clips saved within the last ``window_sec`` seconds."""
    if not window_sec or window_sec <= 0:
        return set()
    import time as _t
    now = _t.time() if now is None else now
    out = set()
    for c in entries:
        t = parse_ts(c.timestamp)
        if t is not None and 0 <= now - t <= window_sec:
            out.add(c.path)
    return out


# ----------------------------------------------------------------------
# Chorus builder
# ----------------------------------------------------------------------

def build_layered_picks(live_entries: list, fallback_paths: list[str],
                        recent_n: int, random_n: int,
                        max_layers: int, min_q: float,
                        chorus_dedup_threshold: float = 0.0,
                        listener_embedding=None,
                        own_voice_threshold: float = 0.30,
                        own_voice_threshold_recent: float = 0.20,
                        recent_paths: Optional[set[str]] = None,
                        pitch_bands_hz: Optional[Sequence[float]] = None,
                        replay_cooldown_sec: float = 0.0,
                        now: Optional[float] = None,
                        rng: Optional[random.Random] = None,
                        ) -> tuple[list[str], list[str], dict]:
    """Build the layered chorus pick list.

    Returns ``(pinned_paths, sampled_paths, info)``. ``pinned_paths`` holds
    the most recent distinct OTHER speakers, newest last (layer_clips plays
    the last element loudest and centred). ``sampled_paths`` holds the
    random, pitch-stratified tail plus any fallback top-up.
    """
    rng = rng or random
    recent_paths = recent_paths or set()
    import time as _t
    now = _t.time() if now is None else now

    # 1. Group by speaker. Un-clustered clips each stand alone.
    by_sid: dict[str, list] = {}
    for i, c in enumerate(live_entries):
        key = c.speaker_id if c.speaker_id else f"__nospk_{i}_{c.path}"
        by_sid.setdefault(key, []).append(c)

    # 2. Drop the listener's own voice before anything else sees the pool.
    own = own_voice_groups(by_sid, listener_embedding,
                           own_voice_threshold, own_voice_threshold_recent,
                           recent_paths)
    own_clips = sum(len(by_sid[k]) for k in own)

    speakers: list[tuple[str, object, object, str]] = []
    for sid, clips in by_sid.items():
        if sid in own:
            continue
        newest = max(clips, key=lambda c: c.timestamp)
        best = max(clips, key=lambda c: (c.score or 0.0, c.timestamp))
        speakers.append((newest.timestamp, newest, best, sid))
    speakers.sort(key=lambda x: x[0], reverse=True)
    recent_n = max(0, recent_n)
    random_n = max(0, random_n)

    # 3. Per-speaker centroids for the chorus dedup.
    centroid_by_sid: dict[str, np.ndarray] = {}
    if chorus_dedup_threshold > 0:
        for sid, clips in by_sid.items():
            embs = [e for e in (_unit(c.speaker_embedding) for c in clips) if e is not None]
            if embs:
                m = _unit(np.mean(np.stack(embs), axis=0))
                if m is not None:
                    centroid_by_sid[sid] = m

    selected: list[np.ndarray] = []
    embedding_rejects = 0

    def _vec(clip, sid):
        v = centroid_by_sid.get(sid)
        return v if v is not None else _unit(clip.speaker_embedding)

    def _too_similar(clip, sid, thr) -> bool:
        if thr <= 0 or not selected:
            return False
        v = _vec(clip, sid)
        if v is None:
            return False
        return any(float(np.dot(v, s)) >= thr for s in selected)

    def _accept(clip, sid):
        v = _vec(clip, sid)
        if v is not None:
            selected.append(v)

    # 4. Pinned: most recent distinct other speakers.
    pinned: list = []
    pinned_sids: list[str] = []
    excluded: set[str] = set()
    for _, newest, _, sid in speakers:
        if len(pinned) >= recent_n:
            break
        if _too_similar(newest, sid, chorus_dedup_threshold):
            embedding_rejects += 1
            excluded.add(sid)
            continue
        _accept(newest, sid)
        pinned.append(newest)
        pinned_sids.append(sid)

    # 5. Random tail, stratified by pitch band.
    pinned_set = set(pinned_sids)
    rest = [e for e in speakers if e[3] not in pinned_set and e[3] not in excluded]
    qualified = [e for e in rest if (e[2].score or 0.0) >= min_q]
    dropped_low_q = len(rest) - len(qualified)

    def _cooled(entry) -> int:
        lp = getattr(entry[2], "last_played_ts", 0.0) or 0.0
        return 1 if (replay_cooldown_sec > 0 and lp > 0
                     and now - lp < replay_cooldown_sec) else 0

    queues: dict[int, list] = {}
    shuffled = list(qualified)
    rng.shuffle(shuffled)
    # Stable sort keeps the shuffle within each cooldown class.
    shuffled.sort(key=_cooled)
    for e in shuffled:
        queues.setdefault(pitch_band(getattr(e[2], "pitch_hz", 0.0), pitch_bands_hz), []).append(e)

    band_counts: dict[int, int] = {}
    for c in pinned:
        b = pitch_band(getattr(c, "pitch_hz", 0.0), pitch_bands_hz)
        band_counts[b] = band_counts.get(b, 0) + 1

    budget = min(random_n, max(0, max_layers - len(pinned)))
    sampled: list = []
    while len(sampled) < budget:
        live_bands = [b for b, q in queues.items() if q]
        if not live_bands:
            break
        # Least-represented band first; unknown pitch (-1) only wins ties
        # after the known bands, ties among known bands broken at random.
        low = min(band_counts.get(b, 0) for b in live_bands)
        tied = [b for b in live_bands if band_counts.get(b, 0) == low]
        known = [b for b in tied if b != -1]
        band = rng.choice(known) if known else -1
        entry = queues[band].pop(0)
        _, _, best, sid = entry
        if _too_similar(best, sid, chorus_dedup_threshold):
            embedding_rejects += 1
            continue
        _accept(best, sid)
        sampled.append(best)
        band_counts[band] = band_counts.get(band, 0) + 1

    # 6. Underfill relaxation (unchanged rule, never reaches own voice).
    relax_filled = 0
    target = recent_n + random_n
    if (len(pinned) + len(sampled) < target and chorus_dedup_threshold > 0):
        relaxed = min(chorus_dedup_threshold * 1.5, 0.7)
        used = {c.path for c in pinned} | {c.path for c in sampled}
        second = [e for e in speakers
                  if e[3] not in pinned_set
                  and e[2].path not in used and e[1].path not in used]
        rng.shuffle(second)
        for _, newest, best, sid in second:
            if len(pinned) + len(sampled) >= min(target, max_layers):
                break
            if (newest.score or 0.0) < min_q and (best.score or 0.0) < min_q:
                continue
            cand = best if (best.score or 0.0) >= (newest.score or 0.0) else newest
            if _too_similar(cand, sid, relaxed):
                continue
            _accept(cand, sid)
            sampled.append(cand)
            relax_filled += 1

    pinned_paths = list(reversed([c.path for c in pinned]))
    sampled_paths = [c.path for c in sampled]

    # 7. Fallback top-up when the live pool is too small.
    remaining = min(target - len(pinned_paths) - len(sampled_paths),
                    max_layers - len(pinned_paths) - len(sampled_paths))
    if remaining > 0 and fallback_paths:
        fb = list(fallback_paths)
        rng.shuffle(fb)
        sampled_paths.extend(fb[:remaining])

    bands_heard = sorted({pitch_band(getattr(c, "pitch_hz", 0.0), pitch_bands_hz)
                          for c in pinned + sampled})
    info = {
        "distinct_speakers": len(speakers),
        "pinned_count": len(pinned_paths),
        "sampled_count": len(sampled_paths),
        "dropped_low_q": dropped_low_q,
        "embedding_rejects": embedding_rejects,
        "relax_filled": relax_filled,
        "pinned_sids": pinned_sids,
        "own_voice_speakers": len(own),
        "own_voice_clips": own_clips,
        "listener_identified": _unit(listener_embedding) is not None,
        "pitch_bands": bands_heard,
    }
    return pinned_paths, sampled_paths, info
