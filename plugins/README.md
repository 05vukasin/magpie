# Optional plugins (cargo features, off by default)

Planned: `onnx-vad` (Silero VAD, MIT), `onnx-embed` (CAM++ speaker embeddings, Apache-2.0),
`onnx-emotion` (any model the user has a licence for). magpie never downloads a model and never
requires one: the core works without any of them. Each model is described by a manifest
(source, revision, sha256, licence) supplied by the user.
