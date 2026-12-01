#!/usr/bin/env python3
"""Build the second primary stress evaluation ("eval2"): held-out speakers assembled into
calls of about 60 to 120 s, with one or two speakers and a per-turn expected stress.

Every turn is written in the label schema read by ``magpie-cli eval`` (start, end, role,
speaker, emotion, intensity, expected_stress, shout, scream) plus the optional flags
``restricted`` (whispered: restricted speech) and ``low_arousal`` (sleepy: flat, low arousal)
read by ``magpie-cli eval2``, and provenance fields (level, clips, opening, affect) that the
harness ignores.

Only speakers and sentences that no fit has seen are used:

* CREMA-D (Cao et al. 2014, ODbL 1.0 / DbCL 1.0): the held-out actors of
  ``train/build_sets.py`` (positions 2, 5 and 8 of every ten in id order). Clips neutral,
  happy at low intensity, and anger, fear and sadness at every level; at least two calls per
  actor.
* Berlin Emo-DB 2.0 (Burkhardt et al. 2005, CC BY 4.0): the held-out speakers of
  ``train/build_sets.py``; neutral, anger, fear and sadness, the items flagged ambiguous in 2.0
  left out.
* BERSt (Tuttosi et al. 2025, CC BY 4.0): the corpus' own test speakers. Each recording is one
  phrase said at three prompted levels in order (speak, raise the voice, shout), cut into
  chunks labelled ``no-shout`` or ``shout``; a call plays whole recordings, prompted affects
  neutral, joy, anger, fear and sadness. The shout label is binary, so the raised level reads
  ``no-shout``: only the first chunk of a recording is normal effort; a later chunk labelled
  ``no-shout`` is ``raised`` (``--berst-binary-effort`` restores the first mapping, normal
  effort for every ``no-shout`` chunk, the set built before this change). Only 48 kHz
  recordings (a call keeps one sample rate; the WAV reader of magpie-cli resamples it).
* Thorsten-Voice emotional v02 (Mueller and Kreutz 2021, CC0): one speaker; sentences NOT in
  the vocal event check (which uses every third sentence in id order). Calls of 30 s or more
  of neutral reading, then 45 s or more of one style (angry, sleepy or whispered), then a short
  neutral return.

Expected stress (a documented mapping, not a measurement; see docs/evaluation.md):

    neutral 15, happy / joy at low intensity or normal effort 20,
    anger, fear, sadness: low 45, medium 60, high 75, unspecified intensity 60,
    BERSt prompted anger, fear or sadness at normal effort 45,
    BERSt raised voice (not shouted): neutral or joy 45 (emotion ``raised``, class other),
    anger, fear or sadness 60 (medium),
    shouted 80, screamed 90 (any prompted affect),
    sleepy 15 (flagged low_arousal), whispered 45 (flagged restricted).

A speaker's clips (BERSt: whole recordings) are dealt round-robin over as many calls as it
takes to keep every call at 120 s or less (one call per 100 s of the speaker's speech to start
with), so every call gets a share of every label; calls shorter than 60 s are left out. Every
second call of a corpus, and every call with less than 60 s of caller speech, gets a call
taker (the next held-out speaker of the same corpus in id order).

A call: a two-speaker call opens with one call-taker turn (``speaker 1``, role ``op``, a
neutral clip of another held-out speaker of the same corpus) and alternates call-taker and
caller turns; the caller is ``speaker 2``. A one-speaker call has only the caller
(``speaker 1``). The caller opens with neutral speech (turns marked ``opening``) so the
baselines warm up on the usual voice. A caller turn is up to three consecutive clips with the
same label (0.25 s of silence between clips, 0.6 s between turns). The caller's other turns
follow a pattern: ``escalation`` (expected stress rising), ``de-escalation`` (falling) or
``mixed`` (a fixed pseudo-random order), assigned in turn per corpus; BERSt calls play
recordings in a fixed pseudo-random order (``episodes``) and Thorsten calls are
``neutral-<style>``. Every order comes from sha256 keys: the output is deterministic.

Usage (standard library only; run with ``python3 -I``):

    python3 -I train/build_eval2.py <data root> <out dir> [--berst-binary-effort]

``<data root>`` holds ``crema-d/``, ``emodb/``, ``berst/`` and ``thorsten-emotional/`` as
described in their manifests. The output directory gets ``calls/<name>.wav`` (16-bit mono,
the corpus' sample rate) and ``calls/<name>.json``, plus ``set.json`` (the mapping, every
call with its duration, turns and checksums, and the totals).
"""

import csv
import hashlib
import json
import math
import os
import sys
import wave

CLIP_GAP_S = 0.25
TURN_GAP_S = 0.6
MAX_CLIPS_PER_TURN = 3
OPENING_CLIPS = 3
MIN_CALL_S = 60.0
MAX_CALL_S = 120.0
MIN_CLIP_S = 0.5
CALLER_SPEECH_PER_CALL_S = 100.0
PATTERNS = ("escalation", "de-escalation", "mixed")
DISTRESS = ("anger", "fear", "sadness")

# The expected stress of each label category (see the module docstring).
STRESS = {
    "neutral": 15,
    "calm-positive": 20,
    "LO": 45,
    "MD": 60,
    "HI": 75,
    "XX": 60,
    "effort-normal": 45,
    "raised-calm": 45,
    "effort-raised": 60,
    "shout": 80,
    "scream": 90,
    "sleepy": 15,
    "whisper": 45,
}
LEVEL_INTENSITY = {"LO": "low", "MD": "medium", "HI": "strong", "XX": "normal"}

CREMA_EMOTION = {
    "ANG": "anger",
    "FEA": "fear",
    "SAD": "sadness",
    "HAP": "happy",
    "NEU": "neutral",
}
EMODB_EMOTION = {"neutral": "neutral", "anger": "anger", "fear": "fear", "sadness": "sadness"}
BERST_AFFECTS = ("neutral", "joy", "anger", "fear", "sadness")
BERST_RATE = 48000
THORSTEN_STYLES = ("angry", "sleepy", "whisper")
THORSTEN_CALLS_PER_STYLE = 2
THORSTEN_NEUTRAL_S = 30.0
THORSTEN_STYLE_S = 45.0
THORSTEN_RETURN = 2


def map_label(emotion, level="XX", effort=None):
    """The turn label fields of one clip, or None when the clip is not used.

    ``emotion``: neutral, happy, joy, anger, fear, sadness, sleepy or whisper.
    ``level``: LO, MD, HI or XX (unspecified). ``effort``: None, ``no-shout``, ``raised``,
    ``shout`` or ``scream`` (BERSt). Returns emotion, intensity, expected_stress, level and the
    flags.
    """
    if effort == "raised":
        # A raised voice that was not judged a shout: not calm speech, not shouting.
        if emotion in DISTRESS:
            return {"emotion": emotion, "intensity": "medium",
                    "expected_stress": STRESS["effort-raised"], "level": "raised"}
        if emotion in ("neutral", "happy", "joy"):
            return {"emotion": "raised", "intensity": "normal",
                    "expected_stress": STRESS["raised-calm"], "level": "raised",
                    "affect": emotion}
        return None
    if effort in ("shout", "scream"):
        out = {
            "emotion": emotion if emotion in DISTRESS else effort,
            "intensity": "strong" if effort == "shout" else "peak",
            "expected_stress": STRESS[effort],
            "level": effort,
            effort: True,
        }
        if emotion not in DISTRESS:
            out["affect"] = emotion
        return out
    if emotion == "neutral":
        return {"emotion": "neutral", "intensity": "normal", "expected_stress": STRESS["neutral"],
                "level": "XX"}
    if emotion in ("happy", "joy"):
        if level == "LO" or effort == "no-shout":
            return {"emotion": emotion, "intensity": "low",
                    "expected_stress": STRESS["calm-positive"], "level": "LO"}
        return None
    if emotion in DISTRESS:
        if effort == "no-shout":
            return {"emotion": emotion, "intensity": "low",
                    "expected_stress": STRESS["effort-normal"], "level": "no-shout"}
        if level not in LEVEL_INTENSITY:
            return None
        return {"emotion": emotion, "intensity": LEVEL_INTENSITY[level],
                "expected_stress": STRESS[level], "level": level}
    if emotion == "sleepy":
        return {"emotion": "sleepy", "intensity": "normal", "expected_stress": STRESS["sleepy"],
                "level": "XX", "low_arousal": True}
    if emotion == "whisper":
        return {"emotion": "whisper", "intensity": "normal",
                "expected_stress": STRESS["whisper"], "level": "XX", "restricted": True}
    return None


def label_key(label):
    """Clips with the same key may share a turn."""
    return tuple(sorted((k, str(v)) for k, v in label.items()))


def stable_key(*parts):
    """A deterministic ordering key (sha256 of the parts)."""
    return hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def held_out(position):
    """Positions 2, 5 and 8 of every ten (in speaker id order) are held out (as build_sets.py)."""
    return position % 10 in (2, 5, 8)


def wav_info(path):
    """(sample rate, frames) of a 16-bit mono PCM WAV."""
    with wave.open(path, "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError(f"{path}: expected mono 16-bit PCM")
        return w.getframerate(), w.getnframes()


def usable(rate, frames):
    """Clips shorter than ``MIN_CLIP_S`` (a few corpus files are empty or truncated) are left
    out."""
    return frames >= MIN_CLIP_S * rate


def clip(path, cid, label, rate, frames):
    """One clip: its file, an id, its label fields, sample rate and length in frames."""
    return {"path": path, "clip": cid, "label": label, "rate": rate, "frames": frames}


def blocks_of(clips, max_clips=MAX_CLIPS_PER_TURN):
    """Consecutive clips with the same label, in groups of at most ``max_clips``."""
    blocks = []
    for c in clips:
        if blocks and len(blocks[-1]) < max_clips and \
                label_key(blocks[-1][0]["label"]) == label_key(c["label"]):
            blocks[-1].append(c)
        else:
            blocks.append([c])
    return blocks


def group_blocks(clips, seed, max_clips=MAX_CLIPS_PER_TURN):
    """Clips grouped by label (each group in a fixed pseudo-random order), then cut into
    blocks of at most ``max_clips``."""
    groups = {}
    for c in clips:
        groups.setdefault(label_key(c["label"]), []).append(c)
    blocks = []
    for key in sorted(groups):
        members = sorted(groups[key], key=lambda c: stable_key(seed, "g", c["clip"]))
        for i in range(0, len(members), max_clips):
            blocks.append(members[i:i + max_clips])
    return blocks


def order_blocks(blocks, pattern, seed):
    """The caller's blocks in the order of ``pattern``."""
    def tie(b):
        return stable_key(seed, "o", b[0]["clip"])

    def stress(b):
        return b[0]["label"]["expected_stress"]

    if pattern == "escalation":
        return sorted(blocks, key=lambda b: (stress(b), tie(b)))
    if pattern == "de-escalation":
        return sorted(blocks, key=lambda b: (-stress(b), tie(b)))
    if pattern in ("mixed", "episodes"):
        return sorted(blocks, key=tie)
    raise ValueError(pattern)


def interleave(caller_blocks, op_clips, two_speaker):
    """The turn sequence: (speaker, role, clips, opening). With a call taker, the call opens
    with one call-taker turn and the two alternate; call-taker clips are used in order and
    reused from the start when they run out."""
    turns = []
    caller = "speaker 2" if two_speaker else "speaker 1"
    k = 0
    for i, (blk, opening) in enumerate(caller_blocks):
        if two_speaker and op_clips and (i == 0 or not opening):
            turns.append(("speaker 1", "op", [op_clips[k % len(op_clips)]], False))
            k += 1
        turns.append((caller, "caller", blk, opening))
    return turns


def layout(turns, rate, clip_gap_s=CLIP_GAP_S, turn_gap_s=TURN_GAP_S):
    """Start and end of every turn, in samples, and the call length: clips of a turn are
    separated by ``clip_gap_s`` of silence, turns by ``turn_gap_s``."""
    clip_gap = int(round(clip_gap_s * rate))
    turn_gap = int(round(turn_gap_s * rate))
    pos = 0
    spans = []
    for n, (_, _, clips, _) in enumerate(turns):
        if n:
            pos += turn_gap
        start = pos
        for i, c in enumerate(clips):
            if i:
                pos += clip_gap
            pos += c["frames"]
        spans.append((start, pos))
    return spans, pos


def call_label(turns, spans, total, rate, meta):
    """The label JSON of a call."""
    out_turns = []
    for (speaker, role, clips, opening), (s, e) in zip(turns, spans):
        lab = clips[0]["label"]
        t = {
            "start": round(s / rate, 4),
            "end": round(e / rate, 4),
            "role": role,
            "speaker": speaker,
            "emotion": lab["emotion"],
            "intensity": lab["intensity"],
            "expected_stress": lab["expected_stress"],
            "level": lab["level"],
        }
        for flag in ("shout", "scream", "restricted", "low_arousal", "affect"):
            if flag in lab:
                t[flag] = lab[flag]
        if opening:
            t["opening"] = True
        t["clips"] = [c["clip"] for c in clips]
        out_turns.append(t)
    label = dict(meta)
    label["duration"] = round(total / rate, 4)
    label["turns"] = out_turns
    return label


def read_frames(path):
    with wave.open(path, "rb") as w:
        return w.readframes(w.getnframes())


def write_call(out_dir, name, turns, meta, clip_gap_s=CLIP_GAP_S, turn_gap_s=TURN_GAP_S):
    """Writes ``<name>.wav`` and ``<name>.json``; returns the label."""
    rates = {c["rate"] for _, _, clips, _ in turns for c in clips}
    if len(rates) != 1:
        raise ValueError(f"{name}: clips at several sample rates {sorted(rates)}")
    rate = rates.pop()
    spans, total = layout(turns, rate, clip_gap_s, turn_gap_s)
    pcm = bytearray()
    for (_, _, clips, _), (start, _) in zip(turns, spans):
        pcm += b"\x00\x00" * (start - len(pcm) // 2)
        for i, c in enumerate(clips):
            if i:
                pcm += b"\x00\x00" * int(round(clip_gap_s * rate))
            data = read_frames(c["path"])
            if len(data) != 2 * c["frames"]:
                raise ValueError(f"{c['path']}: length changed")
            pcm += data
    if len(pcm) != 2 * total:
        raise AssertionError(f"{name}: layout and audio disagree")
    with wave.open(os.path.join(out_dir, name + ".wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(bytes(pcm))
    label = call_label(turns, spans, total, rate, meta)
    with open(os.path.join(out_dir, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(label, f, indent=1)
        f.write("\n")
    return label


def plan_calls(speech_s, per_call_s=CALLER_SPEECH_PER_CALL_S):
    """Number of calls for ``speech_s`` seconds of one speaker's speech."""
    return max(1, math.ceil(speech_s / per_call_s))


def speech_seconds(clips):
    return sum(c["frames"] / c["rate"] for c in clips)


def caller_sequence(clips, pattern, seed, opening=OPENING_CLIPS):
    """Opening neutral clips (as one block), then the other clips as blocks in the order of
    ``pattern``. Returns [(block, opening)]."""
    neutral = sorted((c for c in clips if c["label"]["emotion"] == "neutral"),
                     key=lambda c: stable_key(seed, "n", c["clip"]))
    first = neutral[:opening]
    rest = [c for c in clips if c not in first]
    seq = [(first, True)] if first else []
    seq += [(b, False) for b in order_blocks(group_blocks(rest, seed), pattern, seed)]
    return seq


# ---------------------------------------------------------------- corpora


def crema_speakers(root):
    """{actor: (sex, [clip])} of the held-out CREMA-D actors."""
    corpus = os.path.join(root, "crema-d")
    sexes = {}
    with open(os.path.join(corpus, "meta", "VideoDemographics.csv"), newline="") as f:
        for row in csv.DictReader(f):
            sexes[row["ActorID"]] = row["Sex"].strip().lower()
    by_actor = {}
    wav_dir = os.path.join(corpus, "AudioWAV")
    for fname in sorted(os.listdir(wav_dir)):
        if not fname.endswith(".wav"):
            continue
        actor, _sentence, emo, level = fname[:-4].split("_")
        by_actor.setdefault(actor, []).append((fname, emo, level))
    out = {}
    for pos, actor in enumerate(sorted(by_actor)):
        if not held_out(pos):
            continue
        clips = []
        for fname, emo, level in by_actor[actor]:
            if emo not in CREMA_EMOTION:
                continue
            lab = map_label(CREMA_EMOTION[emo], level)
            if lab is None:
                continue
            path = os.path.join(wav_dir, fname)
            rate, frames = wav_info(path)
            if not usable(rate, frames):
                continue
            clips.append(clip(path, fname[:-4], lab, rate, frames))
        out[actor] = (sexes.get(actor, "unknown"), clips)
    return out


def emodb_speakers(root):
    """{speaker: (sex, [clip])} of the held-out Emo-DB speakers."""
    base = os.path.join(root, "emodb", "extracted", "emodb_2.0")
    sexes = {}
    with open(os.path.join(base, "db.speaker.csv"), newline="") as f:
        for row in csv.DictReader(f):
            sexes["%02d" % int(row["speaker"])] = row["gender"].strip().lower()
    ambiguous = set()
    with open(os.path.join(base, "db.emotion.categories.ambiguous.csv"), newline="") as f:
        for row in csv.DictReader(f):
            ambiguous.add(row["file"])
    rows = {}
    with open(os.path.join(base, "db.emotion.csv"), newline="") as f:
        for row in csv.DictReader(f):
            name = os.path.basename(row["file"])[:-4]
            rows.setdefault(name[:2], []).append(row)
    out = {}
    for pos, spk in enumerate(sorted(rows)):
        if not held_out(pos):
            continue
        clips = []
        for row in sorted(rows[spk], key=lambda r: r["file"]):
            if row["file"] in ambiguous or row["emotion"] not in EMODB_EMOTION:
                continue
            lab = map_label(EMODB_EMOTION[row["emotion"]], "XX")
            path = os.path.join(base, row["file"])
            rate, frames = wav_info(path)
            if not usable(rate, frames):
                continue
            clips.append(clip(path, os.path.basename(row["file"])[:-4], lab, rate, frames))
        out[spk] = (sexes.get(spk, "unknown"), clips)
    return out


def chunk_no(file_name):
    """Chunk order inside a BERSt recording: chunk00, chunk01, ... or chunka, chunkb, ..."""
    tag = os.path.basename(file_name).replace("chunk", "").replace(".wav", "")
    return int(tag) if tag.isdigit() else ord(tag[0]) - ord("a")


def berst_effort(shout_level, position, binary=False):
    """The effort of a BERSt chunk from its binary label and its position in the recording.

    The actors said each phrase at three prompted levels in order (speak, raise the voice,
    shout); the label marks only the chunks judged a shout. So a ``no-shout`` chunk is normal
    effort only as the first chunk of its recording, and ``raised`` later (``binary``: the
    first mapping, normal effort for every ``no-shout`` chunk)."""
    if shout_level == "shout" or binary or position == 0:
        return shout_level
    return "raised"


def berst_speakers(root, binary=False):
    """{speaker: (sex, [[clip] per recording, chunk order])} of the BERSt test speakers,
    48 kHz recordings whose prompted affect is used and whose every chunk is labelled."""
    base = os.path.join(root, "berst", "files", "berst-data", "test")
    recs = {}
    sexes = {}
    with open(os.path.join(base, "metadata.csv"), newline="") as f:
        for r in csv.DictReader(f):
            recs.setdefault((r["user_id"], r["audio_id"]), []).append(r)
            sexes[r["user_id"]] = r["gender"].strip().lower()
    out = {}
    for (user, audio_id) in sorted(recs):
        rows = sorted(recs[(user, audio_id)], key=lambda r: chunk_no(r["file_name"]))
        affect = rows[0]["affect"].strip()
        if affect not in BERST_AFFECTS or any(r["affect"].strip() != affect for r in rows):
            continue
        clips = []
        ok = True
        for pos, r in enumerate(rows):
            level = r["shout_level"].strip()
            if level not in ("shout", "no-shout"):
                ok = False
                break
            path = os.path.join(base, r["file_name"])
            rate, frames = wav_info(path)
            if rate != BERST_RATE or not usable(rate, frames):
                ok = False
                break
            cid = "berst-%s-%s-%02d" % (user[5:13], audio_id[11:19], chunk_no(r["file_name"]))
            lab = map_label(affect, effort=berst_effort(level, pos, binary))
            clips.append(clip(path, cid, lab, rate, frames))
        if ok and clips:
            out.setdefault(user, (sexes[user], []))[1].append(clips)
    return out


def thorsten_sentences(root):
    """(base dir, sentence ids not in the vocal event check), sorted."""
    base = os.path.join(root, "thorsten-emotional", "extracted", "thorsten-emotional_v02")
    guids = sorted(n[:-4] for n in os.listdir(os.path.join(base, "neutral")) if n.endswith(".wav"))
    check = set(guids[::3])
    return base, [g for g in guids if g not in check]


# ---------------------------------------------------------------- assembly


def two_speaker_rule(ordinal, caller_speech_s):
    """Whether a call gets a call taker: every second call, and every call with less than
    60 s of caller speech (so that it reaches about a minute)."""
    return ordinal % 2 == 1 or caller_speech_s < 60.0


def call_seconds(turns):
    """Length of a call in seconds, from its layout."""
    rate = turns[0][2][0]["rate"]
    return layout(turns, rate)[1] / rate


def deal(items, n, key):
    """Items grouped by ``key`` (groups in sorted order, as given inside a group), then dealt
    round-robin into ``n`` parts, so every part gets a share of every group."""
    groups = {}
    for x in items:
        groups.setdefault(key(x), []).append(x)
    parts = [[] for _ in range(n)]
    k = 0
    for g in sorted(groups):
        for x in groups[g]:
            parts[k % n].append(x)
            k += 1
    return parts


def split_until_fits(n0, make_calls, max_call_s=MAX_CALL_S):
    """``make_calls(n)`` for n = n0, n0 + 1, ... until no call is longer than ``max_call_s``
    (at most six tries; the last try is kept)."""
    calls = []
    for n in range(n0, n0 + 6):
        calls = make_calls(n)
        if all(call_seconds(turns) <= max_call_s for _, turns, _ in calls):
            break
    return calls


def build_clip_corpus(speakers, corpus, source, out_dir, min_call_s, min_calls=1):
    """CREMA-D or Emo-DB: per speaker, its clips dealt into calls; returns the labels."""
    ids = sorted(speakers)
    state = {"ordinal": 0}
    planned = []
    for si, spk in enumerate(ids):
        sex, clips = speakers[spk]
        ordered = sorted(clips, key=lambda c: stable_key(spk, "d", c["clip"]))
        op_spk = ids[(si + 1) % len(ids)] if len(ids) > 1 else None
        op_pool = []
        if op_spk is not None:
            op_pool = sorted((c for c in speakers[op_spk][1] if c["label"]["emotion"] == "neutral"),
                             key=lambda c: stable_key(spk, "op", c["clip"]))

        def make_calls(n, spk=spk, sex=sex, ordered=ordered, op_spk=op_spk, op_pool=op_pool):
            calls = []
            ordinal = state["ordinal"]
            for j, part in enumerate(deal(ordered, n, lambda c: label_key(c["label"]))):
                name = f"{corpus}-{spk}-{'abcdefgh'[j]}"
                pattern = PATTERNS[ordinal % len(PATTERNS)]
                two = bool(op_pool) and two_speaker_rule(ordinal, speech_seconds(part))
                ordinal += 1
                turns = interleave(caller_sequence(part, pattern, name), op_pool, two)
                meta = call_meta(source, corpus, pattern, spk, sex, op_spk if two else None,
                                 speakers[op_spk][0] if two else None)
                calls.append((name, turns, meta))
            return calls

        n0 = max(min_calls, plan_calls(speech_seconds(clips)))
        calls = split_until_fits(n0, make_calls)
        state["ordinal"] += len(calls)
        planned += calls
    labels = [finish(out_dir, name, turns, meta, min_call_s) for name, turns, meta in planned]
    return [x for x in labels if x is not None]


def call_meta(source, corpus, pattern, caller, sex, op=None, op_sex=None):
    meta = {"source": source, "corpus": corpus, "pattern": pattern}
    if op is None:
        meta["speakers"] = {"speaker 1": {"role": "caller", "id": f"{corpus} {caller}", "sex": sex}}
    else:
        meta["speakers"] = {
            "speaker 1": {"role": "op", "id": f"{corpus} {op}", "sex": op_sex},
            "speaker 2": {"role": "caller", "id": f"{corpus} {caller}", "sex": sex},
        }
    return meta


def finish(out_dir, name, turns, meta, min_call_s):
    """Writes the call when it is long enough; returns (name, label) or None."""
    rate = turns[0][2][0]["rate"]
    _, total = layout(turns, rate)
    if total / rate < min_call_s:
        print(f"{name}: {total / rate:.1f} s, shorter than {min_call_s} s: left out")
        return None
    return name, write_call(out_dir, name, turns, meta)


def build_berst(speakers, out_dir, min_call_s):
    """BERSt: per speaker, whole recordings dealt into calls (every prompted affect spread over
    the calls), played in a fixed pseudo-random order."""
    ids = sorted(speakers)
    state = {"ordinal": 0}
    planned = []
    for si, spk in enumerate(ids):
        sex, recordings = speakers[spk]
        recordings = sorted(recordings, key=lambda r: stable_key(spk, "r", r[0]["clip"]))
        op_spk, op_pool = None, []
        for o in (ids[(si + d) % len(ids)] for d in range(1, len(ids))):
            pool = [c for r in speakers[o][1] for c in r
                    if c["label"]["emotion"] == "neutral" and c["label"]["level"] == "XX"]
            if len(pool) >= 3:
                op_spk = o
                op_pool = sorted(pool, key=lambda c: stable_key(spk, "op", c["clip"]))
                break

        def make_calls(n, spk=spk, sex=sex, recordings=recordings, op_spk=op_spk,
                       op_pool=op_pool):
            calls = []
            ordinal = state["ordinal"]
            parts = deal(recordings, n, lambda r: r[0]["label"].get("affect", r[0]["label"]["emotion"]))
            for j, part in enumerate(parts):
                mine = sorted(part, key=lambda r: stable_key(spk, "p", r[0]["clip"]))
                name = f"berst-{spk[5:13]}-{'abcdefgh'[j]}"
                # Opening: the first normal-effort chunks of up to two neutral recordings.
                opening = [r[0] for r in mine
                           if r[0]["label"]["emotion"] == "neutral"
                           and r[0]["label"]["level"] == "XX"][:2]
                seq = [(opening, True)] if opening else []
                for r in mine:
                    rest = [c for c in r if c not in opening]
                    seq += [(b, False) for b in blocks_of(rest)]
                speech = speech_seconds([c for r in mine for c in r])
                two = bool(op_pool) and two_speaker_rule(ordinal, speech)
                ordinal += 1
                turns = interleave(seq, op_pool, two)
                meta = call_meta("BERSt test speakers (synthetic call)", "berst", "episodes",
                                 spk[5:13], sex, op_spk[5:13] if two else None,
                                 speakers[op_spk][0] if two else None)
                calls.append((name, turns, meta))
            return calls

        n0 = plan_calls(speech_seconds([c for r in recordings for c in r]))
        calls = split_until_fits(n0, make_calls)
        state["ordinal"] += len(calls)
        planned += calls
    labels = [finish(out_dir, name, turns, meta, min_call_s) for name, turns, meta in planned]
    return [x for x in labels if x is not None]


def build_thorsten(root, out_dir, min_call_s):
    base, sentences = thorsten_sentences(root)
    order = sorted(sentences, key=lambda g: stable_key("thorsten", g))
    used = set()
    labels = []

    def take(style, seconds, limit=None):
        got, total = [], 0.0
        for g in order:
            if g in used:
                continue
            path = os.path.join(base, style, g + ".wav")
            if not os.path.exists(path):
                continue
            rate, frames = wav_info(path)
            if not usable(rate, frames):
                continue
            used.add(g)
            got.append(clip(path, f"thorsten-{style}-{g[:12]}", map_label(
                "anger" if style == "angry" else "neutral" if style == "neutral" else style),
                rate, frames))
            total += frames / rate
            if (limit is not None and len(got) >= limit) or (limit is None and total >= seconds):
                break
        return got

    for k in range(THORSTEN_CALLS_PER_STYLE):
        for style in THORSTEN_STYLES:
            name = f"thorsten-{style}-{'ab'[k]}"
            neutral = take("neutral", THORSTEN_NEUTRAL_S)
            target = take(style, THORSTEN_STYLE_S)
            back = take("neutral", 0.0, THORSTEN_RETURN)
            seq = [(neutral[:OPENING_CLIPS], True)]
            seq += [(b, False) for b in blocks_of(neutral[OPENING_CLIPS:])]
            seq += [(b, False) for b in blocks_of(target)]
            seq += [(b, False) for b in blocks_of(back)]
            turns = interleave(seq, [], False)
            meta = call_meta("Thorsten-Voice emotional, unused sentences (synthetic call)",
                             "thorsten", f"neutral-{style}", "thorsten", "male")
            got = finish(out_dir, name, turns, meta, min_call_s)
            if got:
                labels.append(got)
    return labels


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def summary(labels, calls_dir):
    """Per-call and total statistics for set.json."""
    calls = []
    total = {"calls": 0, "seconds": 0.0, "turns": 0, "by_corpus": {}, "by_expected": {}}
    for name, lab in labels:
        n_turns = len(lab["turns"])
        flags = {f: sum(1 for t in lab["turns"] if t.get(f)) for f in
                 ("shout", "scream", "restricted", "low_arousal")}
        calls.append({
            "name": name,
            "corpus": lab["corpus"],
            "pattern": lab["pattern"],
            "speakers": len(lab["speakers"]),
            "duration": lab["duration"],
            "turns": n_turns,
            "flags": flags,
            "wav_sha256": sha256_file(os.path.join(calls_dir, name + ".wav")),
            "json_sha256": sha256_file(os.path.join(calls_dir, name + ".json")),
        })
        total["calls"] += 1
        total["seconds"] = round(total["seconds"] + lab["duration"], 4)
        total["turns"] += n_turns
        c = total["by_corpus"].setdefault(lab["corpus"], {"calls": 0, "seconds": 0.0, "turns": 0,
                                                          "two_speaker": 0})
        c["calls"] += 1
        c["seconds"] = round(c["seconds"] + lab["duration"], 4)
        c["turns"] += n_turns
        c["two_speaker"] += int(len(lab["speakers"]) == 2)
        for t in lab["turns"]:
            key = str(t["expected_stress"])
            total["by_expected"][key] = total["by_expected"].get(key, 0) + 1
    return calls, total


def main():
    args = sys.argv[1:]
    binary = "--berst-binary-effort" in args
    args = [a for a in args if a != "--berst-binary-effort"]
    if len(args) != 2:
        sys.exit(__doc__)
    root, out = args
    calls_dir = os.path.join(out, "calls")
    os.makedirs(calls_dir, exist_ok=True)
    labels = []
    labels += build_clip_corpus(crema_speakers(root), "crema",
                                "CREMA-D held-out actors (synthetic call)", calls_dir, MIN_CALL_S,
                                min_calls=2)
    labels += build_clip_corpus(emodb_speakers(root), "emodb",
                                "Emo-DB 2.0 held-out speakers (synthetic call)", calls_dir,
                                MIN_CALL_S)
    labels += build_berst(berst_speakers(root, binary), calls_dir, MIN_CALL_S)
    labels += build_thorsten(root, calls_dir, MIN_CALL_S)
    written = {n + ext for n, _ in labels for ext in (".wav", ".json")}
    stale = sorted(f for f in os.listdir(calls_dir) if f not in written)
    for f in stale:
        print(f"warning: {f} is not part of this set (left from an earlier run?)")
    calls, total = summary(labels, calls_dir)
    with open(os.path.join(out, "set.json"), "w", encoding="utf-8") as f:
        mapping = {k: v for k, v in STRESS.items()
                   if not (binary and k in ("raised-calm", "effort-raised"))}
        json.dump({"stress_mapping": mapping, "clip_gap_s": CLIP_GAP_S, "turn_gap_s": TURN_GAP_S,
                   "calls": calls, "total": total}, f, indent=1)
        f.write("\n")
    print(json.dumps(total, indent=1))


if __name__ == "__main__":
    main()
