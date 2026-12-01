# Training tiny heads (only where rules cannot reach the bar)

Logistic regression or a small MLP (a few thousand weights), exported as JSON. Training data
must allow commercial use: CC0, CC-BY, CC BY-SA, ODbL, or own recordings with a rights
assignment. Every dataset is listed in a manifest with source, revision, sha256 and licence.
Outputs of models with non-commercial licences are never used as training labels.
- `build_events.py`: the vocal event evaluation manifest (FSD50K, BERSt, Thorsten-Voice and the acted calls; see docs/calibration.md, Vocal events).
- `build_eval2.py`: the second primary stress evaluation (held-out speakers of CREMA-D, Emo-DB, BERSt and Thorsten-Voice assembled into 60 to 120 s calls with a per-turn expected stress; see docs/evaluation.md, Second primary evaluation). Tests: `python3 -I -m unittest discover -s train -p 'test_*.py'`.
