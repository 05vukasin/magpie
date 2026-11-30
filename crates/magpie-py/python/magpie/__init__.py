"""magpie: deterministic vocal affect from speech.

Stress, arousal, vocal events (crying, laughing, shouting, screaming) and call severity, read
from how a voice changes relative to the same speaker's own baseline in the call. Signal
processing, trackers and readable fuzzy rules: the same audio always gives the same numbers,
and every frame lists the rules that fired.

Two entry points, both taking 16 kHz mono floats (a numpy array or a sequence of floats):

* ``Engine``: streaming; ``push`` audio per speaker as it arrives, get one dict per step back,
  ask ``call_score()`` at any time.
* ``analyze``: a whole call at once (16 or 8 kHz, optional speaker turns), returning
  ``{"frames": [...], "call": {...}}`` with the same keys as ``magpie-cli analyze --json``.

The heavy work runs in Rust without the GIL.
"""

from ._magpie import SAMPLE_RATE, Engine, __version__, analyze

__all__ = ["SAMPLE_RATE", "Engine", "__version__", "analyze"]
