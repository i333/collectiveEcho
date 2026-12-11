"""
Simulate many gallery sessions against the chorus + memory code, offline.

No microphone, no ECAPA model, no soundfile: visitors are synthetic speaker
embeddings whose statistics match what this installation logged on real
clips (same-person pairs average ~0.33 cosine, different visitors ~0.12;
see config.yaml speaker.similarity_threshold notes). Each visitor also has
a voice pitch drawn from lower / middle / higher ranges.

The run plays thousands of triggers in visits (one person saying the phrase
1-4 times, sometimes a pair taking turns), restarts the app every
``--restart-every`` triggers (state.json written, reloaded, speakers
re-clustered), and reports:

  own_voice_heard   share of responses that contained the listener's voice
  own_voice_loudest share where the listener was the loudest, centred layer
  bands_per_chorus  distinct pitch bands heard per chorus (when the pool has them)
  id_churn          share of clips whose speaker id changed across a restart
  state_survived    whether every restart reloaded the full clip memory

Run it twice to compare: ``--mode before`` uses the chorus exactly as it was
(no listener check, uniform random tail); ``--mode after`` uses the new rules.

    python3 scripts/simulate_echo_sessions.py --triggers 3000 --mode after
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from modules import chorus  # noqa: E402
from modules.memory_store import MemoryStore  # noqa: E402

DIM = 192


def install_numpy_scipy_shim():
    """Provide scipy.cluster.hierarchy.linkage/fcluster + squareform in pure
    numpy when scipy isn't installed, so the simulation runs anywhere.
    Average linkage, distance criterion — same semantics the store uses."""
    try:
        import scipy.cluster.hierarchy  # noqa: F401
        return False
    except ImportError:
        pass
    import types

    def squareform(cond, checks=False):
        return np.asarray(cond)  # store passes a square matrix through us

    def linkage(dist, method="average"):
        return np.asarray(dist)

    def fcluster(D, t, criterion="distance"):
        # Average linkage with Lance-Williams updates on a full matrix.
        D = np.array(D, dtype=np.float64)
        n = D.shape[0]
        np.fill_diagonal(D, np.inf)
        size = np.ones(n)
        alive = np.ones(n, dtype=bool)
        members = {i: [i] for i in range(n)}
        while alive.sum() > 1:
            sub = np.where(alive)[0]
            M = D[np.ix_(sub, sub)]
            k = int(np.argmin(M))
            i, j = sub[k // len(sub)], sub[k % len(sub)]
            if D[i, j] > t:
                break
            D[i, :] = (size[i] * D[i, :] + size[j] * D[j, :]) / (size[i] + size[j])
            D[:, i] = D[i, :]
            D[i, i] = np.inf
            size[i] += size[j]
            alive[j] = False
            D[j, :] = np.inf
            D[:, j] = np.inf
            members[i] += members.pop(j)
        labels = np.zeros(n, dtype=int)
        for lbl, m in enumerate(sorted(members.values(), key=min), start=1):
            labels[m] = lbl
        return labels

    scipy = types.ModuleType("scipy")
    cluster = types.ModuleType("scipy.cluster")
    hierarchy = types.ModuleType("scipy.cluster.hierarchy")
    spatial = types.ModuleType("scipy.spatial")
    distance = types.ModuleType("scipy.spatial.distance")
    hierarchy.linkage = linkage
    hierarchy.fcluster = fcluster
    distance.squareform = squareform
    scipy.cluster, cluster.hierarchy = cluster, hierarchy
    scipy.spatial, spatial.distance = spatial, distance
    sys.modules.update({
        "scipy": scipy, "scipy.cluster": cluster,
        "scipy.cluster.hierarchy": hierarchy,
        "scipy.spatial": spatial, "scipy.spatial.distance": distance,
    })
    return True


@dataclass
class Visitor:
    vid: int
    proto: np.ndarray
    pitch: float


class VoiceWorld:
    """Synthetic embeddings: unit(proto + a*room + noise*sigma)."""

    def __init__(self, rng: np.random.Generator, same=0.33, diff=0.12):
        # Solve for room weight a and noise sigma from target cosines.
        t = 1.0 / (same - diff)
        self.a = float(np.sqrt(diff * t))
        self.sigma = float(np.sqrt(t - 1.0 - diff * t))
        self.rng = rng
        self.room = self._unit(rng.standard_normal(DIM))

    @staticmethod
    def _unit(v):
        return (v / np.linalg.norm(v)).astype(np.float32)

    def new_visitor(self, vid: int) -> Visitor:
        r = self.rng.random()
        if r < 0.45:
            pitch = self.rng.normal(118, 15)      # lower voices
        elif r < 0.55:
            pitch = self.rng.normal(180, 12)      # middle
        else:
            pitch = self.rng.normal(225, 22)      # higher voices
        return Visitor(vid, self._unit(self.rng.standard_normal(DIM)), float(pitch))

    def say(self, v: Visitor) -> np.ndarray:
        noise = self.rng.standard_normal(DIM) / np.sqrt(DIM) * self.sigma
        return self._unit(v.proto + self.a * self.room + noise)


class FakeIdentifier:
    enabled = True

    def __init__(self, threshold):
        self.similarity_threshold = threshold

    def embed(self, audio, sr):  # never called: every clip carries an embedding
        raise RuntimeError

    _anchor = None

    def assign(self, emb, centroids):
        from modules.speaker import SpeakerIdentifier
        ident = SpeakerIdentifier.__new__(SpeakerIdentifier)
        ident.similarity_threshold = self.similarity_threshold
        return SpeakerIdentifier.assign(ident, emb, centroids, anchor_path=self._anchor)


def make_cfg(state_file, live_dir, mode):
    return {
        "memory": {
            "max_clips": 120, "state_file": state_file,
            "live_dir": live_dir, "fallback_dir": os.path.join(live_dir, "fb"),
            "live_dir_too": os.path.join(live_dir, "too"),
            "fallback_dir_too": os.path.join(live_dir, "fbtoo"),
            "eviction_policy": "fifo",
        },
        "speaker": {"cluster_across_buckets": mode == "after"},
    }


def old_refine(embs, labels, min_sim, max_iterations=10):
    """The refinement loop exactly as it shipped before this change."""
    for _ in range(max_iterations):
        unique = np.unique(labels)
        centroids = np.zeros((len(unique), embs.shape[1]), dtype=np.float32)
        idx = {int(l): i for i, l in enumerate(unique)}
        for l in unique:
            m = embs[labels == l].mean(axis=0)
            centroids[idx[int(l)]] = m / max(np.linalg.norm(m), 1e-9)
        cc = embs @ centroids.T
        for i in range(len(labels)):
            cc[i, idx[int(labels[i])]] = -1.0
        best = np.argmax(cc, axis=1)
        best_sim = cc[np.arange(len(labels)), best]
        new = labels.copy()
        for i in range(len(labels)):
            if best_sim[i] >= min_sim:
                new[i] = unique[best[i]]
        if int((new != labels).sum()) == 0:
            break
        labels = new
    return labels, max_iterations


def run(triggers: int, mode: str, restart_every: int, seed: int,
        threshold: float = 0.30, own_thr: float = 0.30, own_thr_recent: float = 0.20,
        verbose: bool = True) -> dict:
    install_numpy_scipy_shim()
    import modules.memory_store as ms
    if not hasattr(ms, "_new_refine_labels"):
        ms._new_refine_labels = ms._refine_labels
    # "before" reproduces the old refinement loop; "after" uses the new one.
    ms._refine_labels = old_refine if mode == "before" else ms._new_refine_labels

    rng = np.random.default_rng(seed)
    prng = random.Random(seed)
    pick_rng = random.Random(seed + 1)
    world = VoiceWorld(rng)
    tmp = tempfile.mkdtemp(prefix="echo_sim_")
    state_file = os.path.join(tmp, "state.json")
    live = os.path.join(tmp, "live")
    os.makedirs(live, exist_ok=True)
    cfg = make_cfg(state_file, live, mode)
    store = MemoryStore(cfg)
    ident = FakeIdentifier(threshold)

    clip_owner: dict[str, int] = {}
    visitors: list[Visitor] = []
    clock = datetime(2026, 12, 1, 18, 0, 0)

    stats = dict(responses=0, own_heard=0, own_loudest=0, bands=[], sizes=[],
                 churn=[], restarts=0, state_lost=0, pool_has_range=0)
    after = mode == "after"

    t = 0
    vid = 0
    while t < triggers:
        # A visit: one person, or a pair taking turns.
        group = []
        for _ in range(1 if prng.random() < 0.7 else 2):
            if visitors and prng.random() < 0.15:
                group.append(prng.choice(visitors))      # a returning visitor
            else:
                v = world.new_visitor(vid)
                vid += 1
                visitors.append(v)
                group.append(v)
        turns = [prng.choice(group) for _ in range(prng.randint(1, 4) * len(group))]
        for speaker in turns:
            if t >= triggers:
                break
            t += 1
            clock += timedelta(seconds=prng.uniform(8, 25))
            now = clock.timestamp()
            listener = world.say(speaker)
            entries = list(store.clips)
            kwargs = {}
            if after:
                kwargs = dict(
                    listener_embedding=listener,
                    own_voice_threshold=own_thr, own_voice_threshold_recent=own_thr_recent,
                    recent_paths=chorus.recent_clip_paths(entries, 60, now=now),
                    pitch_bands_hz=[150, 210], replay_cooldown_sec=180, now=now,
                )
            if after and entries:
                groups = {}
                for c in entries:
                    groups.setdefault(c.speaker_id, []).append(c)
                excl = chorus.own_voice_groups(groups, listener, own_thr, own_thr_recent,
                                               kwargs["recent_paths"])
                others = [k for k, cl in groups.items()
                          if all(clip_owner[c.path] != speaker.vid for c in cl)]
                if others:
                    stats.setdefault("others_excluded", []).append(
                        sum(1 for k in others if k in excl) / len(others))
            pinned, sampled, info = chorus.build_layered_picks(
                entries, [], recent_n=3, random_n=5, max_layers=10, min_q=0.5,
                chorus_dedup_threshold=0.30, rng=pick_rng, **kwargs)
            picks = sampled + pinned
            if picks:
                stats["responses"] += 1
                owners = [clip_owner[p] for p in picks]
                if speaker.vid in owners:
                    stats["own_heard"] += 1
                    by_p = {c.path: c for c in entries}
                    own_ts = [chorus.parse_ts(by_p[p].timestamp) for p in picks
                              if clip_owner[p] == speaker.vid]
                    if any(now - t <= 60 for t in own_ts):
                        stats["own_heard_recent"] = stats.get("own_heard_recent", 0) + 1
                if owners[-1] == speaker.vid:
                    stats["own_loudest"] += 1
                stats["sizes"].append(len(picks))
                pool_bands = {chorus.pitch_band(c.pitch_hz, [150, 210]) for c in entries
                              if clip_owner[c.path] != speaker.vid}
                if len(pool_bands) >= 3:
                    stats["pool_has_range"] += 1
                    by_path = {c.path: c for c in entries}
                    stats["bands"].append(len({chorus.pitch_band(by_path[p].pitch_hz, [150, 210])
                                               for p in picks}))
                store.mark_played(picks)
                for c in store.clips:
                    if c.path in set(picks):
                        c.last_played_ts = now

            # Save this phrase (embedding from the full capture).
            path = os.path.join(live, f"ily_{t:06d}.wav")
            open(path, "wb").close()
            emb = world.say(speaker)
            ident._anchor = path if after else None  # before: random new ids
            sid, _ = ident.assign(emb, store.speaker_centroids())
            store.add_clip(path=path, timestamp=clock.isoformat(), rms=0.1,
                           score=0.9, duration_sec=1.2, is_intimate=False,
                           speaker_id=sid, speaker_embedding=emb.tolist(),
                           pitch_hz=speaker.pitch + rng.normal(0, 6))
            clip_owner[path] = speaker.vid

            if t % restart_every == 0:
                before_ids = {c.path: c.speaker_id for c in store.clips}
                settled = stats.get("settled_ids", {})
                n_before = len(store.clips)
                store = MemoryStore(cfg)           # restart: reload from disk
                stats["restarts"] += 1
                if len(store.clips) != n_before:
                    stats["state_lost"] += 1
                store.backfill_speakers(ident)
                changed = sum(1 for c in store.clips if before_ids.get(c.path) != c.speaker_id)
                stats["churn"].append(changed / max(1, len(store.clips)))
                old = [c for c in store.clips if c.path in settled]
                if old:
                    stats.setdefault("old_churn", []).append(
                        sum(1 for c in old if settled[c.path] != c.speaker_id) / len(old))
                # Second restart with no new clips: ids must not move at all.
                ids1 = {c.path: c.speaker_id for c in store.clips}
                store = MemoryStore(cfg)
                store.backfill_speakers(ident)
                stats.setdefault("idle_churn", []).append(
                    sum(1 for c in store.clips if ids1.get(c.path) != c.speaker_id)
                    / max(1, len(store.clips)))
                stats["settled_ids"] = {c.path: c.speaker_id for c in store.clips}

    r = stats["responses"] or 1
    out = {
        "mode": mode,
        "triggers": triggers,
        "visitors": vid,
        "responses": stats["responses"],
        "own_voice_heard_pct": round(100 * stats["own_heard"] / r, 2),
        "own_voice_loudest_pct": round(100 * stats["own_loudest"] / r, 2),
        "own_voice_heard_same_minute_pct": round(100 * stats.get("own_heard_recent", 0) / r, 2),
        "other_speakers_left_out_pct": round(100 * float(np.mean(stats.get("others_excluded", [0]))), 2),
        "avg_chorus_size": round(float(np.mean(stats["sizes"])) if stats["sizes"] else 0, 2),
        "avg_pitch_bands_when_pool_has_3": round(float(np.mean(stats["bands"])) if stats["bands"] else 0, 2),
        "restarts": stats["restarts"],
        "state_lost_on_restart": stats["state_lost"],
        "id_churn_after_new_clips_pct": round(100 * float(np.mean(stats["churn"])) if stats["churn"] else 0, 2),
        "id_churn_settled_clips_pct": round(100 * float(np.mean(stats.get("old_churn", [0]))), 2),
        "id_churn_idle_restart_pct": round(100 * float(np.mean(stats.get("idle_churn", [0]))), 2),
    }
    if verbose:
        for k, v in out.items():
            print(f"{k:34s} {v}")
    return out


if __name__ == "__main__":
    import logging
    logging.basicConfig(level=logging.WARNING)
    ap = argparse.ArgumentParser()
    ap.add_argument("--triggers", type=int, default=2000)
    ap.add_argument("--mode", choices=["before", "after"], default="after")
    ap.add_argument("--restart-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--own-threshold", type=float, default=0.30)
    ap.add_argument("--own-threshold-recent", type=float, default=0.20)
    a = ap.parse_args()
    run(a.triggers, a.mode, a.restart_every, a.seed,
        own_thr=a.own_threshold, own_thr_recent=a.own_threshold_recent)


def logging_stub():
    import logging
    return logging.getLogger("echo_sim")
