# Concepts

## Change, not category

People differ a lot: one speaker's calm pitch is another's raised voice. magpie therefore
never asks "does this voice sound stressed?" on an absolute scale. Every cue (pitch in
semitones, level and loudness in dB, spectral tilt, alpha ratio, CPPS, speaking rate, pauses)
is compared with the same speaker's own running baseline in this call.

The baseline (`baseline` module) is a fixed-size histogram per cue: its median is the
speaker's usual value and its MAD (median absolute deviation) the usual spread. A cue becomes
a shift (`x - median`, for cues with natural units such as semitones or dB) or a robust z
(`(x - median) / (1.4826 * MAD)`, for unitless cues). The baseline needs a warm-up before it
answers, follows slow drift, and can be frozen during an episode so that a long outburst does
not become the new normal.

## The engine, step by step

The engine (`engine` module) runs everything per speaker. Audio arrives in chunks with a
speaker id and a call time. Two front ends read the same samples: the prosody front end
(pitch, level, spectrum, one set of cues every 10 ms) and the envelope modulation analysis
(how the loudness moves: fast roughness, a syllable rhythm, a breathing rhythm). Their hops
carry the same index, so each 10 ms frame is joined with its modulation features before the
vocal event detectors see it.

Every 10 ms frame also goes to the speaking rate tracker, which counts syllable nuclei
(voiced peaks of the level contour) over the last 4 s. Its articulation rate (nuclei per
second of actual speaking, pauses left out) is compared, in log, with the speaker's own usual
rate: 20 % faster and 20 % slower are the same distance. Speaking faster than usual feeds the
rules about fear-like speech and a flatter spectrum; slower, with more pauses, the rules
about withdrawn speech; a usual rate together with a usual pitch supports a calm reading.

Every step (100 ms by default) the frames are summarised (median pitch, mean level and
spectral balance, pitch range over 2 s, pause share over 3 s, the articulation rate, the
syllabic modulation of the level), compared with the speaker's baselines and handed to the
fuzzy rules. The engine reads from a cold start of 1 s of voiced speech per speaker; until
the baselines have about 10 s behind them, the standard error of their medians widens the
uncertainty band. The baselines stop learning raised speech while stress is high or a vocal
event is active.

## Trackers

Readings arrive once per analysis window and many windows have none (silence, the other
person talking). The trackers (`track` module) turn them into smooth functions of time:

- **Kalman**: one number (arousal, pitch, loudness). During a gap the value stays and its
  uncertainty grows, so the band widens until the speaker is heard again. A window that is
  mostly silence moves the value less.
- **Dirichlet**: a mix of categories (for example emotion labels) as soft evidence that is
  slowly forgotten; the mean is a blend, the spread says how sure the blend is.
- **Beta**: a yes/no event such as crying, decaying towards its prior once it stops.

Invalid input (NaN, negative time steps, zero weights) is ignored and leaves the tracker as
it was.

## Fuzzy rules

Stress is computed by a small Mamdani fuzzy system (`fuzzy` module). Each input has three
terms (low, medium, high); rules read like sentences ("pitch up and spectrum flatter -> high
stress"); a rule with a missing input is skipped. The result is a stress value 0 to 100, its
degrees of membership in low / medium / high, the list of rules that fired with their
strength, and an uncertainty band: the same rules on inputs moved by one standard deviation
up and down.

The default rule base (`deviation`) works on baseline-relative cues. A second base
(`legacy`) reproduces the reference rules on their original inputs with the same numbers.

## Restricted speech is never calm

A speaker who cannot talk freely may whisper, go very quiet or pause a lot. On loudness and
pitch alone that looks like low stress. magpie reports it as a separate output,
`constrained` (0 to 1), and in the default rule base a high `constrained` value lifts the
medium degree and caps the low degree, so restricted speech is never read as calm. At call
level it is reported beside the score (seconds of possibly restricted speech) and never
folded into it.

## Episodes and the call score

The call score (`score` module) is a **vocal distress level, not a risk assessment**. Risk
(intent, plan, means, a threat from another person) is judged from what is said and by a
person; the sound of a voice cannot see it. The score is there to help the person who listens
notice, never to decide for them.

People judge an experience by its worst moments and how it ended, not by its average, and
nobody stays at peak stress for twenty minutes. A mean over the call would dilute exactly the
moments that matter, so the headline score is built from episodes, never from a mean:

1. For each speaker, an episode opens when stress reaches a high threshold and closes when it
   falls below a lower one (hysteresis). Close episodes merge; an episode needs a minimum of
   speech, and a speaker needs a minimum of speech in total.
2. An episode is as intense as its worst few seconds. It is confirmed only when the lower
   edge of the uncertainty band is also high; an unconfirmed episode counts at its confident
   level and is reported as "possible".
3. Episodes combine as independent evidence (noisy-OR): one outburst at 85 gives 85, two give
   91, three give 95, never above 100. The rule and its weight are a design choice, to be
   tested against rated calls.
4. Unmistakable vocal events (crying, screaming, yelling for long enough) set a floor (90, 92
   and 85). These floors are provisional until they are measured against counsellor ratings.
5. A call without episodes scores its worst seconds of the confident level, so calm calls
   stay low, unless the voice was low in arousal (below).

The score comes with a range, reasons with times and a plain-language band:

| Score | Band |
|-------|------|
| below 30 | calm / mild |
| 30 to 50 | noticeable |
| 50 to 70 | moderate |
| 70 to 85 | marked |
| 85 and above | severe (vocal) |

The wording follows clinical distress scales (the Distress Thermometer counts 4 of 10 as the
screening threshold and 8 to 10 as severe; 40 and 80 here). The bands are provisional until
they are validated (see [evaluation](evaluation.md)). No band says "crisis": a crisis is a
clinical judgement about risk, which audio cannot make.

### Quiet or flat is not calm

A voice that is quieter, flatter, slower or more paused than the same speaker's earlier
speech, or whose arousal drops sharply right after a peak, may belong to someone who is frozen,
exhausted or dissociated rather than calm. Each step can carry such a low-arousal signal
(`Reading::flat`). When it is on for at least 20 % of a speaker's speech (an engineering
default, `Config::low_arousal_share`), the calm-call rule is suspended for that speaker: the
calm level is the stress itself rather than its confident lower edge, and a call that still
looks calm is labelled "low vocal arousal, not necessarily calm" instead.

### Beside the score

Reported next to the score and never folded into it:

- **Safety alerts**, each with a start, an end and a confidence: screaming, shouting by a third
  voice in the background, a call that ended within 10 s of a peak, and possibly restricted
  speech (whispering, very quiet). Alerts are kept even when nobody spoke.
- **Start and end**: the leading speaker's mean stress over the first and the last 15 s of
  their speech, and whether it settled, stayed unchanged or rose (by at least 10 points).
  Helpline studies measure callers near the start and at the end of a call, and the state at
  the end matters; a call that ends higher than it began is worth a check-in whatever its peak.
- **Duration-weighted figures**: seconds above 60 and the share of the leading speaker's speech
  at or above 50. For calls with several episodes such figures predict a whole-call judgement
  about as well as peaks, so they are shown; the headline stays a peak-based score.
- The level at the end of the call and the seconds of restricted speech and of low arousal.

### Engineering defaults

Every number above (60 and 50, the 2 s merge gap, 1 s of speech per episode, the worst 2 s
window, the noisy-OR weight 0.5, the floors, the 20 % share, the 15 s and 10 point trajectory,
the 1 s alert gap and the 10 s cut-off) is an engineering default chosen on signal-processing
grounds, not a clinical constant. Emotional episodes last from seconds to minutes, and one
episode of crying often holds several bursts with quiet between them: a merge gap of 5 to 15 s
joins sobbing with short pauses into one episode. Every value is a field of `score::Config`.

### Whose voice is scored

magpie scores every speaker it is given and does not know who is who. To score only the caller,
give it only the caller's channel or speaker turns. A product must never feed it the voice of
its own staff.
