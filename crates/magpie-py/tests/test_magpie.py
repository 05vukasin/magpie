"""Tests of the Python bindings on synthetic audio only (tones, no recordings)."""

import array
import math

import pytest

import magpie

RATE = 16000

FRAME_KEYS = {
    "t_ms",
    "speaker",
    "speech",
    "stress",
    "band",
    "arousal",
    "cues",
    "events",
    "restricted_speech",
    "fired",
}
CUE_KEYS = {
    "pitch_dev_st",
    "pitch_range_dev_st",
    "alpha_dev_db",
    "loudness_dev_db",
    "cpps_dev_db",
    "voicing",
    "pause_ratio",
    "rate_dev_z",
    "syllable_hz",
}
EVENT_KEYS = {"cry", "laugh", "shout", "scream", "restricted"}
SCORE_KEYS = {
    "score",
    "lo",
    "hi",
    "band",
    "speaker",
    "peak_at",
    "episodes",
    "confirmed_episodes",
    "label",
    "reasons",
    "alerts",
    "crying_s",
    "yelling_s",
    "screaming_s",
    "restricted_s",
    "low_arousal_s",
    "low_arousal",
    "seconds_high",
    "speech_above_pct",
    "end_level",
    "trajectory",
}
BANDS = {"-", "calm / mild", "noticeable", "moderate", "marked", "severe (vocal)"}
LABELS = BANDS | {"low vocal arousal, not necessarily calm"}


def voice(seconds, rate=RATE, f0=140.0):
    """A voice-like synthetic signal: a harmonic tone with slow vibrato and a 4 Hz syllable
    envelope, as a list of floats."""
    out = []
    phase = 0.0
    for n in range(int(seconds * rate)):
        t = n / rate
        f = f0 * (1.0 + 0.03 * math.sin(2 * math.pi * 0.5 * t))
        phase += 2 * math.pi * f / rate
        tone = sum(math.sin(k * phase) / k for k in range(1, 6))
        envelope = 0.5 + 0.5 * math.sin(2 * math.pi * 4.0 * t) ** 2
        out.append(0.1 * envelope * tone)
    return out


VOICE_3S = voice(3.0)


def test_module_metadata():
    assert magpie.SAMPLE_RATE == 16000
    assert isinstance(magpie.__version__, str) and magpie.__version__


def test_push_returns_frames_with_all_keys():
    engine = magpie.Engine()
    frames = engine.push(0, VOICE_3S, 0)
    assert len(frames) >= 25  # 3 s at one frame per 100 ms step
    for f in frames:
        assert set(f) == FRAME_KEYS
        assert set(f["cues"]) == CUE_KEYS
        assert set(f["events"]) == EVENT_KEYS
        assert f["speaker"] == 0
        assert 0.0 <= f["speech"] <= 1.0
        assert isinstance(f["fired"], list)
        if f["band"] is not None:
            lo, hi = f["band"]
            assert lo <= hi
    times = [f["t_ms"] for f in frames]
    assert times == sorted(times)
    assert times[-1] <= 3000


def test_step_ms_sets_the_frame_rate():
    fine = magpie.Engine(step_ms=100).push(0, VOICE_3S, 0)
    coarse = magpie.Engine(step_ms=500).push(0, VOICE_3S, 0)
    assert len(coarse) < len(fine)
    assert len(coarse) >= 4


def test_call_score_keys():
    engine = magpie.Engine()
    engine.push(0, VOICE_3S, 0)
    score = engine.call_score()
    assert set(score) == SCORE_KEYS
    assert score["band"] in BANDS
    assert score["label"] in LABELS
    assert isinstance(score["alerts"], list)
    assert isinstance(score["reasons"], list)
    for r in score["reasons"]:
        assert set(r) == {"text", "t"}
        assert isinstance(r["text"], str)
    assert score["lo"] <= score["hi"]


def test_empty_call_has_no_score():
    score = magpie.Engine().call_score()
    assert score["score"] is None
    assert score["band"] == "-"
    result = magpie.analyze([])
    assert result["frames"] == []
    assert result["call"]["score"] is None


def test_deterministic():
    a = magpie.Engine()
    b = magpie.Engine()
    assert a.push(0, VOICE_3S, 0) == b.push(0, VOICE_3S, 0)
    assert a.call_score() == b.call_score()
    assert magpie.analyze(VOICE_3S) == magpie.analyze(VOICE_3S)


def test_chunking_does_not_change_the_output():
    whole = magpie.Engine().push(0, VOICE_3S, 0)
    engine = magpie.Engine()
    chunked = []
    chunk = 1232  # whole milliseconds (77 ms), deliberately not a multiple of the 10 ms hop
    for start in range(0, len(VOICE_3S), chunk):
        chunked += engine.push(0, VOICE_3S[start : start + chunk], start * 1000 // RATE)
    assert chunked == whole


def test_analyze_matches_streaming():
    engine = magpie.Engine()
    frames = []
    for start in range(0, len(VOICE_3S), 1600):
        frames += engine.push(0, VOICE_3S[start : start + 1600], start // 16)
    result = magpie.analyze(VOICE_3S)
    assert set(result) == {"frames", "call"}
    assert result["frames"] == frames
    assert set(result["call"]) == SCORE_KEYS


def test_8khz_input_is_upsampled():
    narrow = voice(3.0, rate=8000)
    result = magpie.analyze(narrow, sample_rate=8000)
    assert len(result["frames"]) >= 25
    assert result["frames"][-1]["t_ms"] <= 3000
    assert set(result["call"]) == SCORE_KEYS


def test_other_sample_rates_are_refused():
    with pytest.raises(ValueError):
        magpie.analyze(VOICE_3S, sample_rate=44100)


def test_silence_then_more_speech():
    engine = magpie.Engine()
    engine.push(0, VOICE_3S, 0)
    assert engine.silence(3000, 2000) is None
    later = engine.push(0, VOICE_3S, 5000)
    assert later
    # The first step of a push may end a few ms before it (frames still in the analysis span).
    assert all(f["t_ms"] > 4900 for f in later)
    assert later[-1]["t_ms"] > 7500
    assert set(engine.call_score()) == SCORE_KEYS


def test_two_speakers_with_turns():
    two = VOICE_3S + voice(3.0, f0=210.0)
    as_tuples = magpie.analyze(two, turns=[(0.0, 3.0, 0), (3.0, 6.0, 1)])
    speakers = {f["speaker"] for f in as_tuples["frames"]}
    assert speakers == {0, 1}
    as_dicts = magpie.analyze(
        two,
        turns=[{"start": 0.0, "end": 3.0, "speaker": 0}, {"start": 3.0, "end": 6.0, "speaker": 1}],
    )
    assert as_dicts == as_tuples
    # Names are numbered in order of first appearance.
    named = magpie.analyze(two, turns=[(0.0, 3.0, "caller"), (3.0, 6.0, "agent")])
    assert named == as_tuples


def test_turns_must_be_well_formed():
    with pytest.raises(ValueError):
        magpie.analyze(VOICE_3S, turns=[{"start": 0.0}])
    with pytest.raises(TypeError):
        magpie.analyze(VOICE_3S, turns=[(0.0, 1.0, -1)])
    with pytest.raises(TypeError):
        magpie.analyze(VOICE_3S, turns=["not a turn"])


def test_array_module_and_tuples_are_accepted():
    as_list = magpie.analyze(VOICE_3S)
    assert magpie.analyze(array.array("f", VOICE_3S)) == as_list
    assert magpie.analyze(tuple(VOICE_3S)) == as_list


def test_bytes_and_str_are_refused():
    with pytest.raises(TypeError):
        magpie.Engine().push(0, b"\x00\x00\x80\x3f", 0)
    with pytest.raises(TypeError):
        magpie.analyze("not audio")


def test_numpy_arrays():
    np = pytest.importorskip("numpy")
    as_list = magpie.analyze(VOICE_3S)
    assert magpie.analyze(np.asarray(VOICE_3S, dtype=np.float32)) == as_list
    # float64 is cast to float32 the same way Python floats are.
    assert magpie.analyze(np.asarray(VOICE_3S, dtype=np.float64)) == as_list
    # A strided view is copied, not misread.
    doubled = np.repeat(np.asarray(VOICE_3S, dtype=np.float32), 2)
    assert magpie.analyze(doubled[::2]) == as_list
    with pytest.raises(ValueError):
        magpie.analyze(np.zeros((2, 1600), dtype=np.float32))


def test_non_finite_samples_do_not_crash():
    bad = list(VOICE_3S)
    bad[100] = float("nan")
    bad[200] = float("inf")
    result = magpie.analyze(bad)
    assert set(result["call"]) == SCORE_KEYS
