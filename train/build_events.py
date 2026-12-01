#!/usr/bin/env python3
"""Build the vocal event evaluation manifest: one row per clip, with its classes, its split and
an optional lead-in of the same speaker's ordinary speech.

The engine reads events relative to the speaker's own baseline, so a clip is evaluated after a
short neutral lead-in from the same speaker where the corpus has one; without it the clip is a
cold start (the baseline warms up on the clip itself, after 1 s of voiced frames).

Corpora (all allow commercial use; see docs/calibration.md and docs/ATTRIBUTION-FSD50K.md):

* FSD50K (Fonseca et al. 2022, dataset CC BY 4.0), only the clips whose own licence is CC0 or
  CC-BY, as selected in ``selection.csv``. Classes from the clip labels: cry
  (Crying_and_sobbing), scream (Screaming), shout (Shout, Yell), laugh (Laughter, Giggle),
  whisper (Whispering); other (Sigh, Gasp, Breathing, none of the five) and speech (speech
  negatives). Most crying clips are infants or small children (about 400 Hz and up, the
  opposite of an adult caller): a crying clip whose title names one (``INFANT_TITLE``) is
  ``cry-infant``, reported apart and neither a positive nor a negative of the crying detector;
  the others are ``cry`` (adult or unknown). No same-speaker neutral speech exists: every clip is a cold start. Split by the
  Freesound uploader, so no uploader is in both FIT and HELD-OUT: an uploader is HELD-OUT when
  the first 8 bytes of sha256(uploader name), as an integer, are 2, 5 or 8 modulo 10.
* BERSt (Tuttosi et al. 2025, CC BY 4.0): one phrase per clip, ``shout`` or ``no-shout``
  (the shout label covers shouts and screams). Lead-in: the first (normal effort) no-shout
  chunk of each of the same speaker's recordings, the clip's own recording first, until 4 s,
  never the clip itself. Split by the corpus' own speaker splits: train and validation are FIT,
  test is HELD-OUT.
* Acted emotional speech as hard negatives: the one-speaker calls of CREMA-D (Cao et al.
  2014, ODbL 1.0 / DbCL 1.0) and Berlin Emo-DB 2.0 (Burkhardt et al. 2005, CC BY 4.0) built
  by ``train/build_sets.py`` (four neutral clips, then the speaker's emotional clips), each
  whole call one clip of class ``acted``, with the FIT / HELD-OUT speaker split of those sets.
  Read from ``derived/crema-calls`` and ``derived/emodb-calls`` when present.
* Thorsten-Voice emotional v02 (Mueller and Kreutz 2021, CC0): one speaker; every third
  sentence (sorted by id) in the styles neutral, angry, sleepy and whisper, each after 12 s of
  the same speaker's neutral clips of other sentences. An extra held-out check only.

Usage (standard library only; run with ``python3 -I``):

    python3 -I train/build_events.py <data root> <out.csv>

``<data root>`` holds ``fsd50k-sel/``, ``berst/`` and ``thorsten-emotional/`` as described in
their manifests. Output columns: id, corpus, split (fit, heldout, extra), group (uploader or
speaker), classes (``|``-separated), path, lead (``|``-separated paths, may be empty), sentence.
The output is deterministic.
"""

import csv
import hashlib
import os
import re
import sys

BERST_LEAD_S = 4.0
THORSTEN_LEAD_S = 12.0
THORSTEN_STYLES = ("neutral", "angry", "sleepy", "whisper")

FSD_CLASSES = (
    ("cry", ("Crying_and_sobbing",)),
    ("scream", ("Screaming",)),
    ("shout", ("Shout", "Yell")),
    ("laugh", ("Laughter", "Giggle")),
    ("whisper", ("Whispering",)),
)
FSD_OTHER = ("Sigh", "Gasp", "Breathing")
INFANT_TITLE = re.compile(
    r"baby|babies|bebe|infant|newborn|toddler|child|kid|month|crib|vauva|tantrum|babble|"
    r"screech|\u05ea\u05d9\u05e0\u05d5\u05e7|\u05d1\u05ea ",
    re.IGNORECASE,
)


def held_out(name):
    """Deterministic split of a group name: about 30 % held out."""
    h = int.from_bytes(hashlib.sha256(name.encode("utf-8")).digest()[:8], "big")
    return h % 10 in (2, 5, 8)


def wav_seconds(path):
    """Duration of a PCM WAV from its header (data chunk size over byte rate)."""
    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError(path)
        byte_rate = None
        while True:
            hdr = f.read(8)
            if len(hdr) < 8:
                raise ValueError(path)
            cid, size = hdr[:4], int.from_bytes(hdr[4:], "little")
            if cid == b"fmt ":
                body = f.read(size)
                byte_rate = int.from_bytes(body[8:12], "little")
                if size & 1:
                    f.read(1)
            elif cid == b"data":
                return size / byte_rate
            else:
                f.seek(size + (size & 1), 1)


def fsd_rows(root):
    base = os.path.join(root, "fsd50k-sel")
    out = []
    with open(os.path.join(base, "selection.csv"), newline="") as f:
        for r in csv.DictReader(f):
            labels = set(r["labels"].split(","))
            classes = [c for c, names in FSD_CLASSES if labels & set(names)]
            if "cry" in classes and INFANT_TITLE.search(r["title"]):
                classes[classes.index("cry")] = "cry-infant"
            if not classes:
                if r["selection_reason"] == "speech-negative":
                    classes = ["speech"]
                elif labels & set(FSD_OTHER):
                    classes = ["other"]
                else:
                    continue
            path = os.path.join(base, "audio", r["split"], r["fname"] + ".wav")
            out.append(
                {
                    "id": "fsd-" + r["fname"],
                    "corpus": "fsd50k",
                    "split": "heldout" if held_out(r["uploader"]) else "fit",
                    "group": r["uploader"],
                    "classes": "|".join(classes),
                    "path": path,
                    "lead": "",
                    "sentence": "",
                }
            )
    out.sort(key=lambda x: int(x["id"][4:]))
    return out


def chunk_no(file_name):
    """Chunk order inside a recording: chunk00, chunk01, ... or chunka, chunkb, ..."""
    tag = os.path.basename(file_name).replace("chunk", "").replace(".wav", "")
    return int(tag) if tag.isdigit() else ord(tag[0]) - ord("a")


def berst_rows(root):
    base = os.path.join(root, "berst", "files", "berst-data")
    rows = []
    for split in ("train", "validation", "test"):
        with open(os.path.join(base, split, "metadata.csv"), newline="") as f:
            for r in csv.DictReader(f):
                level = r["shout_level"].strip()
                if level not in ("shout", "no-shout"):
                    continue
                r["_split"] = split
                r["_path"] = os.path.join(base, split, r["file_name"])
                r["_level"] = level
                rows.append(r)
    rows.sort(key=lambda r: (r["user_id"], r["audio_id"], chunk_no(r["file_name"])))
    # The first no-shout chunk of each recording: the speaker's normal effort.
    first_normal = {}
    for r in rows:
        if r["_level"] == "no-shout" and r["audio_id"] not in first_normal:
            first_normal[r["audio_id"]] = r
    by_user = {}
    for aid, r in sorted(first_normal.items()):
        by_user.setdefault(r["user_id"], []).append(r)
    out = []
    for r in rows:
        pool = [x for x in by_user.get(r["user_id"], []) if x["audio_id"] == r["audio_id"]]
        pool += [x for x in by_user.get(r["user_id"], []) if x["audio_id"] != r["audio_id"]]
        lead, total = [], 0.0
        for x in pool:
            if x["_path"] == r["_path"]:
                continue
            lead.append(x["_path"])
            total += wav_seconds(x["_path"])
            if total >= BERST_LEAD_S:
                break
        out.append(
            {
                "id": "berst-%s-%s-%02d"
                % (r["user_id"][5:13], r["audio_id"][11:19], chunk_no(r["file_name"])),
                "corpus": "berst",
                "split": "heldout" if r["_split"] == "test" else "fit",
                "group": r["user_id"],
                "classes": "berst-shout" if r["_level"] == "shout" else "berst-speak",
                "path": r["_path"],
                "lead": "|".join(lead),
                "sentence": r["script"],
            }
        )
    return out


def thorsten_rows(root):
    base = os.path.join(root, "thorsten-emotional", "extracted", "thorsten-emotional_v02")
    guids = sorted(
        n[:-4] for n in os.listdir(os.path.join(base, "neutral")) if n.endswith(".wav")
    )
    picked = guids[::3]
    out = []
    for g in picked:
        # Lead-in: neutral clips of the following sentences (wrapping), never this one.
        lead, total = [], 0.0
        i = guids.index(g)
        k = 1
        while total < THORSTEN_LEAD_S and k < len(guids):
            p = os.path.join(base, "neutral", guids[(i + k) % len(guids)] + ".wav")
            lead.append(p)
            total += wav_seconds(p)
            k += 1
        for style in THORSTEN_STYLES:
            path = os.path.join(base, style, g + ".wav")
            if not os.path.exists(path):
                continue
            out.append(
                {
                    "id": "th-%s-%s" % (style, g[:12]),
                    "corpus": "thorsten",
                    "split": "extra",
                    "group": "thorsten",
                    "classes": "th-" + style,
                    "path": path,
                    "lead": "|".join(lead),
                    "sentence": g,
                }
            )
    return out


def acted_rows(root):
    out = []
    for corpus, sub in (("crema", "crema-calls"), ("emodb", "emodb-calls")):
        base = os.path.join(root, "derived", sub)
        for split in ("fit", "heldout"):
            d = os.path.join(base, split)
            if not os.path.isdir(d):
                continue
            for name in sorted(os.listdir(d)):
                if not name.endswith(".wav"):
                    continue
                stem = name[:-4]
                out.append(
                    {
                        "id": stem,
                        "corpus": corpus,
                        "split": split,
                        "group": stem.rsplit("-", 1)[0] if corpus == "crema" else stem,
                        "classes": "acted",
                        "path": os.path.join(d, name),
                        "lead": "",
                        "sentence": "",
                    }
                )
    return out


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    root, out_path = sys.argv[1], sys.argv[2]
    rows = fsd_rows(root) + berst_rows(root) + thorsten_rows(root) + acted_rows(root)
    cols = ["id", "corpus", "split", "group", "classes", "path", "lead", "sentence"]
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    counts = {}
    for r in rows:
        for c in r["classes"].split("|"):
            key = (r["corpus"], c, r["split"])
            counts[key] = counts.get(key, 0) + 1
    for key in sorted(counts):
        print("%-9s %-12s %-8s %5d" % (key + (counts[key],)))
    print("rows", len(rows))


if __name__ == "__main__":
    main()
