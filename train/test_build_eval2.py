"""Tests of train/build_eval2.py on made-up data only (tiny synthetic WAV files in a temporary
directory, fake corpus layouts with numeric speaker ids).

    python3 -I -m unittest discover -s train -p 'test_*.py'
"""

import json
import math
import os
import shutil
import struct
import sys
import tempfile
import unittest
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import build_eval2 as b  # noqa: E402


def write_wav(path, seconds, rate=16000, hz=200.0):
    """A synthetic tone, mono 16-bit."""
    n = int(round(seconds * rate))
    data = b"".join(
        struct.pack("<h", int(8000 * math.sin(2 * math.pi * hz * i / rate))) for i in range(n)
    )
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data)


def fake_clip(cid, label, seconds=1.0, rate=16000, path=None):
    return b.clip(path or cid, cid, label, rate, int(round(seconds * rate)))


class MappingTest(unittest.TestCase):
    def test_documented_values(self):
        cases = [
            (("neutral", "XX"), ("neutral", "normal", 15)),
            (("happy", "LO"), ("happy", "low", 20)),
            (("anger", "LO"), ("anger", "low", 45)),
            (("fear", "MD"), ("fear", "medium", 60)),
            (("sadness", "HI"), ("sadness", "strong", 75)),
            (("anger", "XX"), ("anger", "normal", 60)),
            (("sleepy", "XX"), ("sleepy", "normal", 15)),
            (("whisper", "XX"), ("whisper", "normal", 45)),
        ]
        for args, (emotion, intensity, stress) in cases:
            got = b.map_label(*args)
            self.assertEqual((got["emotion"], got["intensity"], got["expected_stress"]),
                             (emotion, intensity, stress), args)

    def test_flags(self):
        self.assertTrue(b.map_label("whisper")["restricted"])
        self.assertTrue(b.map_label("sleepy")["low_arousal"])
        self.assertNotIn("restricted", b.map_label("neutral"))
        self.assertNotIn("low_arousal", b.map_label("anger", "HI"))

    def test_effort(self):
        shout = b.map_label("fear", effort="shout")
        self.assertEqual((shout["emotion"], shout["intensity"], shout["expected_stress"]),
                         ("fear", "strong", 80))
        self.assertTrue(shout["shout"])
        scream = b.map_label("anger", effort="scream")
        self.assertEqual((scream["intensity"], scream["expected_stress"]), ("peak", 90))
        self.assertTrue(scream["scream"])
        # A shouted non-distress affect is not calm: its emotion is the effort.
        loud = b.map_label("neutral", effort="shout")
        self.assertEqual((loud["emotion"], loud["affect"], loud["expected_stress"]),
                         ("shout", "neutral", 80))
        normal = b.map_label("anger", effort="no-shout")
        self.assertEqual((normal["intensity"], normal["expected_stress"]), ("low", 45))
        self.assertEqual(b.map_label("joy", effort="no-shout")["expected_stress"], 20)
        self.assertEqual(b.map_label("neutral", effort="no-shout")["expected_stress"], 15)
        # A raised voice not judged a shout: not calm, below a shout.
        raised = b.map_label("neutral", effort="raised")
        self.assertEqual((raised["emotion"], raised["affect"], raised["expected_stress"]),
                         ("raised", "neutral", 45))
        self.assertEqual(b.map_label("joy", effort="raised")["emotion"], "raised")
        angry = b.map_label("anger", effort="raised")
        self.assertEqual((angry["emotion"], angry["intensity"], angry["expected_stress"]),
                         ("anger", "medium", 60))
        self.assertIsNone(b.map_label("surprise", effort="raised"))

    def test_berst_effort_from_position(self):
        # Only the first chunk of a recording is normal effort; a later no-shout is raised.
        self.assertEqual(b.berst_effort("no-shout", 0), "no-shout")
        self.assertEqual(b.berst_effort("no-shout", 1), "raised")
        self.assertEqual(b.berst_effort("no-shout", 2), "raised")
        self.assertEqual(b.berst_effort("shout", 0), "shout")
        self.assertEqual(b.berst_effort("shout", 2), "shout")
        # The first mapping: every no-shout chunk is normal effort.
        self.assertEqual(b.berst_effort("no-shout", 1, binary=True), "no-shout")

    def test_unused(self):
        self.assertIsNone(b.map_label("happy", "HI"))
        self.assertIsNone(b.map_label("happy", "XX"))
        self.assertIsNone(b.map_label("disgust", "XX"))
        self.assertIsNone(b.map_label("surprise", effort="no-shout"))
        self.assertIsNone(b.map_label("anger", "ZZ"))

    def test_held_out_positions(self):
        self.assertEqual([p for p in range(20) if b.held_out(p)], [2, 5, 8, 12, 15, 18])


class AssemblyTest(unittest.TestCase):
    def setUp(self):
        self.neu = b.map_label("neutral")
        self.lo = b.map_label("fear", "LO")
        self.hi = b.map_label("anger", "HI")

    def test_blocks_of_groups_consecutive_equal_labels(self):
        clips = [fake_clip(f"c{i}", lab) for i, lab in
                 enumerate([self.neu] * 4 + [self.hi] + [self.neu])]
        blocks = b.blocks_of(clips, max_clips=3)
        self.assertEqual([[c["clip"] for c in blk] for blk in blocks],
                         [["c0", "c1", "c2"], ["c3"], ["c4"], ["c5"]])

    def test_group_blocks_keeps_one_label_per_block(self):
        clips = [fake_clip(f"c{i}", [self.neu, self.hi][i % 2]) for i in range(8)]
        blocks = b.group_blocks(clips, "seed", max_clips=3)
        self.assertEqual(sorted(len(blk) for blk in blocks), [1, 1, 3, 3])
        for blk in blocks:
            self.assertEqual(len({b.label_key(c["label"]) for c in blk}), 1)
        self.assertEqual(blocks, b.group_blocks(list(reversed(clips)), "seed", max_clips=3))

    def test_patterns(self):
        blocks = [[fake_clip(f"c{i}", lab)] for i, lab in
                  enumerate([self.hi, self.neu, self.lo, self.hi, self.neu])]

        def stress(order):
            return [blk[0]["label"]["expected_stress"] for blk in order]

        self.assertEqual(stress(b.order_blocks(blocks, "escalation", "s")), [15, 15, 45, 75, 75])
        self.assertEqual(stress(b.order_blocks(blocks, "de-escalation", "s")),
                         [75, 75, 45, 15, 15])
        mixed = b.order_blocks(blocks, "mixed", "s")
        self.assertEqual(sorted(stress(mixed)), [15, 15, 45, 75, 75])
        self.assertEqual(mixed, b.order_blocks(list(reversed(blocks)), "mixed", "s"))
        with self.assertRaises(ValueError):
            b.order_blocks(blocks, "unknown", "s")

    def test_caller_sequence_opens_with_neutral(self):
        clips = [fake_clip(f"n{i}", self.neu) for i in range(5)]
        clips += [fake_clip(f"h{i}", self.hi) for i in range(2)]
        seq = b.caller_sequence(clips, "escalation", "seed")
        self.assertTrue(seq[0][1])
        self.assertEqual(len(seq[0][0]), b.OPENING_CLIPS)
        self.assertTrue(all(c["label"]["emotion"] == "neutral" for c in seq[0][0]))
        self.assertFalse(any(opening for _, opening in seq[1:]))
        used = [c["clip"] for blk, _ in seq for c in blk]
        self.assertEqual(sorted(used), sorted(c["clip"] for c in clips))

    def test_interleave(self):
        caller = [([fake_clip("o", self.neu)], True), ([fake_clip("x", self.hi)], False),
                  ([fake_clip("y", self.lo)], False)]
        op = [fake_clip("p0", self.neu), fake_clip("p1", self.neu)]
        two = b.interleave(caller, op, True)
        self.assertEqual([(s, r) for s, r, _, _ in two], [
            ("speaker 1", "op"), ("speaker 2", "caller"), ("speaker 1", "op"),
            ("speaker 2", "caller"), ("speaker 1", "op"), ("speaker 2", "caller")])
        # Call-taker clips are reused from the start when they run out.
        self.assertEqual([t[2][0]["clip"] for t in two if t[1] == "op"], ["p0", "p1", "p0"])
        one = b.interleave(caller, op, False)
        self.assertEqual({(s, r) for s, r, _, _ in one}, {("speaker 1", "caller")})
        self.assertEqual(len(one), 3)

    def test_layout(self):
        rate = 1000
        turns = [("speaker 1", "caller", [fake_clip("a", self.neu, 1.0, rate),
                                          fake_clip("b", self.neu, 2.0, rate)], True),
                 ("speaker 1", "caller", [fake_clip("c", self.hi, 0.5, rate)], False)]
        spans, total = b.layout(turns, rate, clip_gap_s=0.25, turn_gap_s=0.6)
        self.assertEqual(spans, [(0, 3250), (3850, 4350)])
        self.assertEqual(total, 4350)

    def test_deal_spreads_every_group(self):
        items = [("a", i) for i in range(4)] + [("b", i) for i in range(2)]
        parts = b.deal(items, 2, lambda x: x[0])
        self.assertEqual(parts, [[("a", 0), ("a", 2), ("b", 0)], [("a", 1), ("a", 3), ("b", 1)]])

    def test_two_speaker_rule(self):
        self.assertFalse(b.two_speaker_rule(0, 80.0))
        self.assertTrue(b.two_speaker_rule(1, 80.0))
        self.assertTrue(b.two_speaker_rule(2, 40.0))

    def test_split_until_fits(self):
        def make(n):
            clips = [fake_clip(f"c{i}", self.neu, 30.0) for i in range(8)]
            parts = b.deal(clips, n, lambda c: 0)
            return [(f"x{j}", b.interleave([(p, False)], [], False), {}) for j, p in
                    enumerate(parts)]

        calls = b.split_until_fits(1, make, max_call_s=100.0)
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(b.call_seconds(t) <= 100.0 for _, t, _ in calls))


class WriteTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="eval2-test-")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def clip_file(self, name, label, seconds, rate=16000):
        path = os.path.join(self.dir, "src", name + ".wav")
        write_wav(path, seconds, rate)
        rate_, frames = b.wav_info(path)
        return b.clip(path, name, label, rate_, frames)

    def test_call_audio_and_label_agree(self):
        neu, hi = b.map_label("neutral"), b.map_label("anger", "HI")
        op = self.clip_file("op1", neu, 0.5)
        turns = b.interleave([([self.clip_file("n1", neu, 0.4), self.clip_file("n2", neu, 0.3)],
                               True), ([self.clip_file("h1", hi, 0.6)], False)], [op], True)
        meta = b.call_meta("made-up corpus (synthetic call)", "made-up", "escalation", "7",
                           "female", "8", "male")
        out = os.path.join(self.dir, "out")
        os.makedirs(out)
        label = b.write_call(out, "call-1", turns, meta)
        with wave.open(os.path.join(out, "call-1.wav"), "rb") as w:
            frames = w.getnframes()
            self.assertEqual((w.getframerate(), w.getnchannels(), w.getsampwidth()),
                             (16000, 1, 2))
        self.assertAlmostEqual(label["duration"], frames / 16000, places=4)
        with open(os.path.join(out, "call-1.json")) as f:
            self.assertEqual(json.load(f), label)
        required = {"start", "end", "role", "speaker", "emotion", "intensity", "expected_stress"}
        for t in label["turns"]:
            self.assertTrue(required <= set(t), t)
            self.assertLess(t["start"], t["end"])
        starts = [t["start"] for t in label["turns"]]
        self.assertEqual(starts, sorted(starts))
        for a, c in zip(label["turns"], label["turns"][1:]):
            self.assertAlmostEqual(c["start"] - a["end"], b.TURN_GAP_S, places=3)
        self.assertEqual([t["role"] for t in label["turns"]], ["op", "caller", "op", "caller"])
        self.assertTrue(label["turns"][1]["opening"])
        self.assertEqual(label["turns"][1]["clips"], ["n1", "n2"])
        self.assertEqual(label["turns"][3]["expected_stress"], 75)
        self.assertEqual(label["speakers"]["speaker 2"]["role"], "caller")
        # The same input gives the same bytes.
        with open(os.path.join(out, "call-1.wav"), "rb") as f:
            first = f.read()
        b.write_call(out, "call-1", turns, meta)
        with open(os.path.join(out, "call-1.wav"), "rb") as f:
            self.assertEqual(f.read(), first)

    def test_mixed_rates_are_refused(self):
        neu = b.map_label("neutral")
        turns = [("speaker 1", "caller", [self.clip_file("a", neu, 0.2, 16000),
                                          self.clip_file("b", neu, 0.2, 22050)], True)]
        with self.assertRaises(ValueError):
            b.write_call(self.dir, "bad", turns, {"source": "made-up"})


class CorpusTest(unittest.TestCase):
    """A fake corpus with the CREMA-D layout: ten numeric actors, short tones."""

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="eval2-corpus-")
        base = os.path.join(self.root, "crema-d")
        os.makedirs(os.path.join(base, "meta"))
        with open(os.path.join(base, "meta", "VideoDemographics.csv"), "w") as f:
            f.write("ActorID,Sex\n")
            for a in range(10):
                f.write(f"{9001 + a},{'Female' if a % 2 else 'Male'}\n")
        for a in range(10):
            actor = str(9001 + a)
            for s in ("AAA", "BBB", "CCC", "DDD"):
                for emo in ("NEU", "ANG", "FEA", "SAD", "HAP", "DIS"):
                    write_wav(os.path.join(base, "AudioWAV", f"{actor}_{s}_{emo}_XX.wav"), 0.6)
            for emo in ("ANG", "FEA", "SAD", "HAP"):
                for level in ("LO", "MD", "HI"):
                    write_wav(os.path.join(base, "AudioWAV", f"{actor}_IEO_{emo}_{level}.wav"),
                              0.6)
            # A truncated file is left out.
            write_wav(os.path.join(base, "AudioWAV", f"{actor}_EEE_NEU_XX.wav"), 0.1)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def test_only_held_out_actors_and_used_labels(self):
        speakers = b.crema_speakers(self.root)
        self.assertEqual(sorted(speakers), ["9003", "9006", "9009"])
        sex, clips = speakers["9003"]
        self.assertEqual(sex, "male")
        emotions = {(c["label"]["emotion"], c["label"]["level"]) for c in clips}
        self.assertNotIn(("happy", "XX"), emotions)
        self.assertNotIn(("happy", "HI"), emotions)
        self.assertIn(("happy", "LO"), emotions)
        self.assertFalse(any(c["label"]["emotion"] == "disgust" for c in clips))
        self.assertFalse(any("EEE" in c["clip"] for c in clips))
        # 4 neutral, 3 x 4 distress at XX, 3 x 3 levels, 1 happy at low intensity
        self.assertEqual(len(clips), 4 + 12 + 9 + 1)

    def test_calls_are_consistent(self):
        out = os.path.join(self.root, "out")
        os.makedirs(out)
        labels = b.build_clip_corpus(b.crema_speakers(self.root), "crema", "made-up source",
                                     out, 0.0, min_calls=2)
        names = [n for n, _ in labels]
        self.assertEqual(names, ["crema-9003-a", "crema-9003-b", "crema-9006-a", "crema-9006-b",
                                 "crema-9009-a", "crema-9009-b"])
        clips_seen = {}
        for name, lab in labels:
            self.assertTrue(os.path.exists(os.path.join(out, name + ".wav")))
            turns = lab["turns"]
            caller = [t for t in turns if t["role"] == "caller"]
            self.assertTrue(caller[0].get("opening"))
            self.assertEqual(caller[0]["emotion"], "neutral")
            if len(lab["speakers"]) == 2:
                self.assertEqual(turns[0]["role"], "op")
                op_id = lab["speakers"]["speaker 1"]["id"]
                self.assertNotEqual(op_id, lab["speakers"]["speaker 2"]["id"])
                self.assertTrue(all(t["emotion"] == "neutral" for t in turns if t["role"] == "op"))
            for t in caller:
                for c in t["clips"]:
                    self.assertNotIn(c, clips_seen, "a caller clip is used once")
                    clips_seen[c] = name
        # every usable clip of every held-out actor is used exactly once as a caller clip
        self.assertEqual(len(clips_seen), 3 * 26)
        # deterministic: a second build gives the same labels
        again = b.build_clip_corpus(b.crema_speakers(self.root), "crema", "made-up source",
                                    out, 0.0, min_calls=2)
        self.assertEqual(again, labels)


class ThorstenTest(unittest.TestCase):
    def test_every_third_sentence_is_left_out(self):
        root = tempfile.mkdtemp(prefix="eval2-th-")
        try:
            d = os.path.join(root, "thorsten-emotional", "extracted", "thorsten-emotional_v02",
                             "neutral")
            os.makedirs(d)
            for i in range(9):
                open(os.path.join(d, f"{i:02d}.wav"), "wb").close()
            _, kept = b.thorsten_sentences(root)
            self.assertEqual(kept, ["01", "02", "04", "05", "07", "08"])
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
