"""Offline checks for the collective echo: own-voice exclusion, voice
variety, stable speaker ids across restarts, and state.json safety.

numpy + pytest only. If scipy isn't installed, the simulation script's
numpy stand-in for average-link clustering is used.

    python3 -m pytest tests/ -q
"""

import json
import os
import random
import sys
from datetime import datetime, timedelta

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

import simulate_echo_sessions as sim  # noqa: E402

sim.install_numpy_scipy_shim()

from modules import chorus  # noqa: E402
from modules.memory_store import ClipEntry, MemoryStore, _cluster_speakers, _refine_labels  # noqa: E402


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def clip(path, sid, emb, ts, pitch=0.0, score=0.9):
    return ClipEntry(path=path, timestamp=ts.isoformat(), rms=0.1, score=score,
                     duration_sec=1.2, is_intimate=False, speaker_id=sid,
                     speaker_embedding=list(map(float, emb)), pitch_hz=pitch)


@pytest.fixture
def voices():
    rng = np.random.default_rng(0)
    return [unit(rng.standard_normal(192)) for _ in range(12)]


T0 = datetime(2026, 12, 1, 20, 0, 0)


def pool(voices, n_speakers=10, per=2, pitches=None):
    out = []
    for s in range(n_speakers):
        for k in range(per):
            ts = T0 + timedelta(minutes=10 * s + k)
            p = pitches[s] if pitches else 0.0
            out.append(clip(f"/a/s{s}_{k}.wav", f"spk_{s}", voices[s], ts, pitch=p))
    return out


# --- own voice --------------------------------------------------------------

def test_listener_never_in_chorus(voices):
    entries = pool(voices)
    for listener in range(10):
        for seed in range(20):
            pinned, sampled, info = chorus.build_layered_picks(
                entries, [], recent_n=3, random_n=5, max_layers=10, min_q=0.5,
                listener_embedding=voices[listener], rng=random.Random(seed),
                now=(T0 + timedelta(hours=3)).timestamp())
            picks = pinned + sampled
            assert picks, "chorus should still play other voices"
            assert not any(p.startswith(f"/a/s{listener}_") for p in picks)
            assert info["own_voice_speakers"] == 1


def test_newest_speaker_is_not_loudest_when_it_is_the_listener(voices):
    # The listener just spoke: they own the newest clip. Before the fix that
    # clip was pinned last, i.e. played loudest and centred.
    entries = pool(voices)
    newest = entries[-1]
    listener = voices[int(newest.path.split("/s")[1].split("_")[0])]
    pinned, _, _ = chorus.build_layered_picks(
        entries, [], recent_n=3, random_n=5, max_layers=10, min_q=0.5,
        listener_embedding=listener, rng=random.Random(1))
    assert pinned and pinned[-1] != newest.path


def test_time_guard_without_embedding(voices):
    entries = pool(voices)
    now = datetime.fromisoformat(entries[-1].timestamp) + timedelta(seconds=20)
    recent = chorus.recent_clip_paths(entries, 60, now=now.timestamp())
    assert recent == {entries[-1].path, entries[-2].path} or entries[-1].path in recent
    pinned, sampled, info = chorus.build_layered_picks(
        entries, [], recent_n=3, random_n=5, max_layers=10, min_q=0.5,
        listener_embedding=None, recent_paths=recent, rng=random.Random(2),
        now=now.timestamp())
    assert not (set(pinned + sampled) & {c.path for c in entries if c.speaker_id == "spk_9"})


def test_loose_threshold_for_clips_from_the_last_minute(voices):
    # A noisy repeat of the same person: cos ~0.25, under the normal bar
    # (0.30) but over the recent bar (0.20).
    rng = np.random.default_rng(5)
    base = voices[0]
    noise = unit(rng.standard_normal(192))
    noise = unit(noise - (noise @ base) * base)
    listener = unit(0.25 * base + np.sqrt(1 - 0.25 ** 2) * noise)
    c = clip("/a/x.wav", "spk_x", base, T0)
    groups = {"spk_x": [c]}
    assert chorus.own_voice_groups(groups, listener, 0.30, 0.20, set()) == set()
    assert chorus.own_voice_groups(groups, listener, 0.30, 0.20, {"/a/x.wav"}) == {"spk_x"}


# --- variety ----------------------------------------------------------------

def test_random_tail_spreads_pitch_bands(voices):
    pitches = [110, 115, 120, 125, 130, 135, 140, 180, 230, 240]  # mostly low
    entries = pool(voices, pitches=pitches)
    seen_all = 0
    for seed in range(50):
        pinned, sampled, info = chorus.build_layered_picks(
            entries, [], recent_n=0, random_n=3, max_layers=10, min_q=0.5,
            pitch_bands_hz=[150, 210], rng=random.Random(seed))
        bands = {chorus.pitch_band(next(c.pitch_hz for c in entries if c.path == p), [150, 210])
                 for p in sampled}
        seen_all += bands == {0, 1, 2}
    assert seen_all == 50


def test_one_clip_per_speaker(voices):
    entries = pool(voices, per=4)
    pinned, sampled, _ = chorus.build_layered_picks(
        entries, [], recent_n=3, random_n=5, max_layers=10, min_q=0.5,
        rng=random.Random(3))
    sids = [p.split("/a/")[1].split("_")[0] for p in pinned + sampled]
    assert len(sids) == len(set(sids))


def test_pitch_estimate_low_vs_high():
    sr = 16000
    t = np.arange(sr) / sr
    low = 0.3 * np.sign(np.sin(2 * np.pi * 110 * t)) * np.hanning(sr)
    high = 0.3 * np.sign(np.sin(2 * np.pi * 230 * t)) * np.hanning(sr)
    assert 95 < chorus.estimate_voice_pitch(low, sr) < 125
    assert 200 < chorus.estimate_voice_pitch(high, sr) < 260
    assert chorus.estimate_voice_pitch(np.zeros(sr), sr) == 0.0


# --- stable speaker ids -----------------------------------------------------

def test_refinement_reaches_a_fixed_point():
    w = sim.VoiceWorld(np.random.default_rng(9))
    vs = [w.new_visitor(i) for i in range(25)]
    embs = np.stack([w.say(v) for v in vs for _ in range(3)])
    labels = np.arange(len(embs)) % 7 + 1  # deliberately messy start
    l1, _ = _refine_labels(embs, labels.copy(), 0.20, max_iterations=50)
    l2, it = _refine_labels(embs, l1.copy(), 0.20, max_iterations=50)
    assert (l1 == l2).all() and it <= 1


def test_ids_survive_restarts_and_evicted_anchor(tmp_path, voices):
    entries = pool(voices, per=3)
    first = _cluster_speakers(entries, 0.30, sim.logging_stub())
    for c, sid in zip(entries, first):
        c.speaker_id = sid
    again = _cluster_speakers(entries, 0.30, sim.logging_stub())
    assert again == first
    # Evict every speaker's earliest clip: ids must not change.
    kept = [c for c in entries if not c.path.endswith("_0.wav")]
    after = _cluster_speakers(kept, 0.30, sim.logging_stub())
    assert after == [c.speaker_id for c in kept]


def test_new_speaker_id_matches_recluster_rule():
    from modules.speaker import SpeakerIdentifier
    ident = SpeakerIdentifier.__new__(SpeakerIdentifier)
    ident.similarity_threshold = 0.30
    v = unit(np.ones(192))
    sid, _ = SpeakerIdentifier.assign(ident, v, [], anchor_path="/a/new.wav")
    c = clip("/a/new.wav", "", v, T0)
    assert _cluster_speakers([c], 0.30, sim.logging_stub()) == [sid]


# --- state.json safety ------------------------------------------------------

def _store(tmp_path):
    cfg = sim.make_cfg(str(tmp_path / "state.json"), str(tmp_path / "live"), "after")
    os.makedirs(tmp_path / "live", exist_ok=True)
    return MemoryStore(cfg), cfg


def _add(store, tmp_path, i, voices):
    p = str(tmp_path / "live" / f"c{i}.wav")
    open(p, "wb").close()
    store.add_clip(path=p, timestamp=(T0 + timedelta(seconds=i)).isoformat(), rms=0.1,
                   score=0.9, duration_sec=1.0, is_intimate=False,
                   speaker_id=f"spk_{i % 3}", speaker_embedding=voices[i % 3].tolist(),
                   pitch_hz=120.0)


def test_corrupt_state_recovers_from_backup(tmp_path, voices):
    store, cfg = _store(tmp_path)
    for i in range(5):
        _add(store, tmp_path, i, voices)
    state = tmp_path / "state.json"
    assert (tmp_path / "state.json.bak").exists()
    state.write_text(state.read_text()[:40])          # power cut mid-write
    store2 = MemoryStore(cfg)
    assert len(store2.clips) >= 4                       # backup is one save behind
    assert any(f.name.startswith("state.json.corrupt-") for f in tmp_path.iterdir())
    assert store2.clips[0].pitch_hz == 120.0


def test_state_round_trip_keeps_everything(tmp_path, voices):
    store, cfg = _store(tmp_path)
    for i in range(6):
        _add(store, tmp_path, i, voices)
    store2 = MemoryStore(cfg)
    assert [c.path for c in store2.clips] == [c.path for c in store.clips]
    assert [c.speaker_id for c in store2.clips] == [c.speaker_id for c in store.clips]
    json.loads((tmp_path / "state.json").read_text())   # valid JSON on disk
    assert not (tmp_path / "state.json.tmp").exists()


# --- many sessions ----------------------------------------------------------

def test_many_sessions_simulation():
    before = sim.run(400, "before", restart_every=100, seed=11, verbose=False)
    after = sim.run(400, "after", restart_every=100, seed=11, verbose=False)
    assert before["own_voice_heard_pct"] > 30
    # Synthetic voices overlap heavily (same person ~0.33 cosine, strangers
    # ~0.12), so a small residue is noise, not a rule gap.
    assert after["own_voice_heard_pct"] < before["own_voice_heard_pct"] / 6
    assert after["own_voice_loudest_pct"] < 4
    assert after["state_lost_on_restart"] == 0
    assert after["id_churn_idle_restart_pct"] == 0.0
    assert after["avg_pitch_bands_when_pool_has_3"] >= before["avg_pitch_bands_when_pool_has_3"]
