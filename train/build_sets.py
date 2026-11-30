#!/usr/bin/env python3
"""Build the clean calibration sets: synthetic one-speaker "calls" from acted corpora.

Each call opens with several neutral clips of one speaker (that speaker's usual voice, so the
baselines warm up on it) and continues with that speaker's emotional clips, separated by
short silences. Every clip becomes one labelled turn, in the label schema read by
`magpie-cli eval` (start, end, speaker, emotion, intensity, expected_stress) plus the corpus
fields `clip`, `level` and `ordinal` used by `magpie-cli calib`.

Speakers are split into FIT and HELD-OUT deterministically by their position in id order
(positions 2, 5 and 8 of every ten are held out, about 30 %). Only the FIT speakers may be used
to fit anything; the HELD-OUT speakers are for reporting.

Corpora (both allow commercial use; see docs/calibration.md for the attribution):

* CREMA-D (Cao et al. 2014, ODbL 1.0 / DbCL 1.0): file names ActorID_Sentence_Emotion_Level.
* Berlin Emo-DB 2.0 (Burkhardt et al. 2005, CC BY 4.0): file names SSTTTEV, emotion codes in
  db.emotion.csv; the items flagged ambiguous in 2.0 are left out.

Usage (standard library only; run with `python3 -I`):

    python3 -I train/build_sets.py crema-d <corpus dir> <out dir>
    python3 -I train/build_sets.py emodb <corpus dir> <out dir>

The output directory gets `fit/` and `heldout/`, each with `<call>.wav` (16 kHz mono 16-bit)
and `<call>.json`, plus `speakers.json` (speaker id, sex, split). Output is deterministic.
"""

import csv
import hashlib
import json
import os
import sys
import wave

RATE = 16000
GAP_S = 0.4
OPENING_NEUTRAL = 4

# Ordinal intensity used by the calibration objective (NEU < LO < MD < HI).
LEVEL_ORDINAL = {"LO": 1, "MD": 2, "HI": 3}

# A coarse expected stress per (emotion, intensity), only so that the harness can compute an
# expected call score; it is not fitted on and not a ground truth.
EXPECTED = {
    "neutral": 10,
    "boredom": 15,
    "happy": 15,
    "disgust": 35,
}
DISTRESS_EXPECTED = {"low": 35, "medium": 55, "normal": 55, "strong": 80}

CREMA_EMOTION = {
    "ANG": "anger",
    "DIS": "disgust",
    "FEA": "fear",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sadness",
}
CREMA_INTENSITY = {"LO": "low", "MD": "medium", "HI": "strong", "XX": "normal"}

EMODB_EMOTION = {
    "anger": "anger",
    "boredom": "boredom",
    "disgust": "disgust",
    "fear": "fear",
    "happiness": "happy",
    "neutral": "neutral",
    "sadness": "sadness",
}
# Emo-DB has no intensity levels: an arousal / distress ordinal instead.
EMODB_ORDINAL = {
    "neutral": 0,
    "boredom": 0,
    "sadness": 1,
    "disgust": 1,
    "anger": 2,
    "fear": 2,
}


def held_out(position):
    """Positions 2, 5 and 8 of every ten (in speaker id order) are held out."""
    return position % 10 in (2, 5, 8)


def expected_stress(emotion, intensity):
    if emotion in ("anger", "fear", "sadness"):
        return DISTRESS_EXPECTED[intensity]
    return EXPECTED[emotion]


def stable_key(*parts):
    """A deterministic ordering key (sha256 of the parts)."""
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def read_pcm(path):
    with wave.open(path, "rb") as w:
        if w.getnchannels() != 1 or w.getsampwidth() != 2 or w.getframerate() != RATE:
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit")
        return w.readframes(w.getnframes())


def write_call(out_dir, name, clips, speaker_sex, source):
    """clips: list of dicts with path, emotion, intensity, level, ordinal, clip."""
    gap = b"\x00\x00" * int(GAP_S * RATE)
    pcm = bytearray()
    turns = []
    for c in clips:
        data = read_pcm(c["path"])
        start = len(pcm) / 2 / RATE
        pcm += data
        end = len(pcm) / 2 / RATE
        turn = {
            "start": round(start, 4),
            "end": round(end, 4),
            "role": "caller",
            "speaker": "speaker 1",
            "emotion": c["emotion"],
            "intensity": c["intensity"],
            "expected_stress": expected_stress(c["emotion"], c["intensity"]),
            "clip": c["clip"],
            "level": c["level"],
            "opening": c.get("opening", False),
        }
        if c["ordinal"] is not None:
            turn["ordinal"] = c["ordinal"]
        turns.append(turn)
        pcm += gap
    with wave.open(os.path.join(out_dir, name + ".wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(bytes(pcm))
    label = {
        "source": source,
        "duration": round(len(pcm) / 2 / RATE, 4),
        "sex": speaker_sex,
        "turns": turns,
    }
    with open(os.path.join(out_dir, name + ".json"), "w") as f:
        json.dump(label, f, indent=1)
        f.write("\n")


def compose(speaker, neutral, emotional, n_calls):
    """Split one speaker's clips into `n_calls` calls, each opening with neutral clips."""
    neutral = sorted(neutral, key=lambda c: stable_key(speaker, "n", c["clip"]))
    emotional = sorted(emotional, key=lambda c: stable_key(speaker, "e", c["clip"]))
    calls = []
    for k in range(n_calls):
        own_neutral = neutral[k::n_calls]
        opening = [dict(c, opening=True) for c in own_neutral[:OPENING_NEUTRAL]]
        rest = own_neutral[OPENING_NEUTRAL:] + emotional[k::n_calls]
        rest.sort(key=lambda c: stable_key(speaker, "r", c["clip"]))
        calls.append(opening + rest)
    return calls


def build_crema(corpus, out):
    sexes = {}
    with open(os.path.join(corpus, "meta", "VideoDemographics.csv")) as f:
        for row in csv.DictReader(f):
            sexes[row["ActorID"]] = row["Sex"].strip().lower()
    clips = {}
    wav_dir = os.path.join(corpus, "AudioWAV")
    for fname in sorted(os.listdir(wav_dir)):
        if not fname.endswith(".wav"):
            continue
        actor, sentence, emo, level = fname[:-4].split("_")
        emotion = CREMA_EMOTION[emo]
        if emo == "NEU":
            ordinal = 0
        elif emo in ("ANG", "FEA", "SAD") and level in LEVEL_ORDINAL:
            ordinal = LEVEL_ORDINAL[level]
        else:
            ordinal = None
        clips.setdefault(actor, []).append(
            {
                "path": os.path.join(wav_dir, fname),
                "clip": fname[:-4],
                "emotion": emotion,
                "intensity": CREMA_INTENSITY[level],
                "level": level,
                "ordinal": ordinal,
            }
        )
    speakers = []
    for pos, actor in enumerate(sorted(clips)):
        split = "heldout" if held_out(pos) else "fit"
        speakers.append({"speaker": actor, "sex": sexes[actor], "split": split})
        d = os.path.join(out, split)
        os.makedirs(d, exist_ok=True)
        neutral = [c for c in clips[actor] if c["emotion"] == "neutral"]
        emotional = [c for c in clips[actor] if c["emotion"] != "neutral"]
        for k, call in enumerate(compose(actor, neutral, emotional, 2)):
            write_call(d, f"crema-{actor}-{'ab'[k]}", call, sexes[actor], "CREMA-D (synthetic call)")
    return speakers


def build_emodb(corpus, out):
    root = os.path.join(corpus, "extracted", "emodb_2.0")
    sexes = {}
    with open(os.path.join(root, "db.speaker.csv")) as f:
        for row in csv.DictReader(f):
            sexes["%02d" % int(row["speaker"])] = row["gender"].strip().lower()
    ambiguous = set()
    with open(os.path.join(root, "db.emotion.categories.ambiguous.csv")) as f:
        for row in csv.DictReader(f):
            ambiguous.add(row["file"])
    clips = {}
    with open(os.path.join(root, "db.emotion.csv")) as f:
        for row in csv.DictReader(f):
            if row["file"] in ambiguous:
                continue
            name = os.path.basename(row["file"])[:-4]
            speaker = name[:2]
            emotion = EMODB_EMOTION[row["emotion"]]
            clips.setdefault(speaker, []).append(
                {
                    "path": os.path.join(root, row["file"]),
                    "clip": name,
                    "emotion": emotion,
                    "intensity": "normal",
                    "level": "XX",
                    "ordinal": EMODB_ORDINAL.get(row["emotion"]),
                }
            )
    speakers = []
    for pos, spk in enumerate(sorted(clips)):
        split = "heldout" if held_out(pos) else "fit"
        speakers.append({"speaker": spk, "sex": sexes[spk], "split": split})
        d = os.path.join(out, split)
        os.makedirs(d, exist_ok=True)
        neutral = [c for c in clips[spk] if c["emotion"] == "neutral"]
        emotional = [c for c in clips[spk] if c["emotion"] != "neutral"]
        for k, call in enumerate(compose(spk, neutral, emotional, 1)):
            write_call(d, f"emodb-{spk}", call, sexes[spk], "Emo-DB 2.0 (synthetic call)")
    return speakers


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("crema-d", "emodb"):
        sys.exit(__doc__)
    corpus, out = sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    speakers = build_crema(corpus, out) if sys.argv[1] == "crema-d" else build_emodb(corpus, out)
    with open(os.path.join(out, "speakers.json"), "w") as f:
        json.dump(speakers, f, indent=1)
        f.write("\n")
    n_held = sum(s["split"] == "heldout" for s in speakers)
    print(f"{len(speakers)} speakers: {len(speakers) - n_held} fit, {n_held} held out -> {out}")


if __name__ == "__main__":
    main()
