"""Type stubs of the native module ``magpie._magpie`` (re-exported by ``magpie``)."""

from collections.abc import Iterable, Sequence
from typing import Any, Literal, Protocol, TypedDict, Union

from typing_extensions import TypeAlias

__version__: str
SAMPLE_RATE: int
"""The sample rate the engine expects, Hz (16000)."""

class _FloatArray(Protocol):
    """A one-dimensional array of real numbers, such as a numpy array of any float dtype."""

    @property
    def ndim(self) -> int: ...
    def astype(self, dtype: str) -> Any: ...
    def tobytes(self) -> bytes: ...

Samples: TypeAlias = Union[_FloatArray, Sequence[float]]
"""Mono audio, nominally -1 to 1: a one-dimensional numpy array or a sequence of floats
(list, tuple, ``array.array``). ``bytes``, ``bytearray`` and ``str`` are refused."""

SpeakerLabel: TypeAlias = Union[int, str]

class TurnDict(TypedDict, total=False):
    """One speaker turn as a dict; ``start`` and ``end`` are required, in seconds."""

    start: float
    end: float
    speaker: SpeakerLabel

Turn: TypeAlias = Union[tuple[float, float, SpeakerLabel], TurnDict]

BandLabel: TypeAlias = Literal[
    "-", "calm / mild", "noticeable", "moderate", "marked", "severe (vocal)"
]
ScoreLabel: TypeAlias = Union[BandLabel, Literal["low vocal arousal, not necessarily calm"]]
AlertKindLabel: TypeAlias = Literal[
    "scream", "third-party shouting", "cut off after peak", "restricted speech"
]

class Cues(TypedDict):
    """Deviations of the cues from the speaker's own baseline (None until it is warm)."""

    pitch_dev_st: float | None
    pitch_range_dev_st: float | None
    alpha_dev_db: float | None
    loudness_dev_db: float | None
    cpps_dev_db: float | None
    voicing: float
    pause_ratio: float
    rate_dev_z: float | None
    syllable_hz: float | None

class Events(TypedDict):
    """Vocal event scores of a step, 0 to 1."""

    cry: float
    laugh: float
    shout: float
    scream: float
    restricted: float

class Frame(TypedDict):
    """One analysed step of one speaker."""

    t_ms: int
    speaker: int
    speech: float
    stress: float | None
    band: list[float] | None
    arousal: float | None
    cues: Cues
    events: Events
    restricted_speech: bool
    fired: list[str]

class Reason(TypedDict):
    """One plain-language reason behind the call score; ``t`` is the moment, seconds."""

    text: str
    t: float | None

class Alert(TypedDict):
    """A safety alert beside the score: what, from when to when (seconds), how sure (0 to 1)."""

    kind: AlertKindLabel
    t_start: float
    t_end: float
    confidence: float

class Trajectory(TypedDict):
    """Mean stress over the first and the last seconds of the leading speaker's speech."""

    start: float
    end: float
    change: float
    direction: Literal["settled", "unchanged", "rose"]

class CallScore(TypedDict):
    """The call score: a vocal distress level, not a risk assessment. The keys of the
    ``call`` object of ``magpie-cli analyze --json``."""

    score: float | None
    lo: float
    hi: float
    band: BandLabel
    label: ScoreLabel
    speaker: int | None
    peak_at: float | None
    episodes: int
    confirmed_episodes: int
    reasons: list[Reason]
    alerts: list[Alert]
    crying_s: float
    yelling_s: float
    screaming_s: float
    restricted_s: float
    low_arousal_s: float
    low_arousal: bool
    seconds_high: float
    speech_above_pct: float | None
    end_level: float | None
    trajectory: Trajectory | None

class Analysis(TypedDict):
    """The result of ``analyze``."""

    frames: list[Frame]
    call: CallScore

class Engine:
    """Streaming analysis of one call.

    Push 16 kHz mono audio per speaker with its call time; every completed step of a speaker
    comes back as a dict. Deterministic, thread-safe, releases the GIL while it works.
    """

    def __init__(self, step_ms: int = 100) -> None:
        """A new engine for one call; ``step_ms`` is the output step in milliseconds."""
    def push(self, speaker: int, samples: Samples, t_ms: int) -> list[Frame]:
        """Pushes 16 kHz samples of ``speaker`` starting at ``t_ms``; returns completed steps."""
    def silence(self, t_ms: int, ms: int) -> None:
        """Marks ``ms`` milliseconds of silence for every speaker, starting at ``t_ms``."""
    def call_score(self) -> CallScore:
        """The call score so far (callable at any time)."""

def analyze(
    samples: Samples,
    sample_rate: Literal[16000, 8000] = 16000,
    turns: Iterable[Turn] | None = None,
) -> Analysis:
    """Analyses a whole call: ``{"frames": [...], "call": {...}}``.

    8 kHz audio is upsampled to 16 kHz. Without ``turns`` the whole call is speaker 0; audio
    outside the turns is silence. Raises ``ValueError`` for another sample rate.
    """
