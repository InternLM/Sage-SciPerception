"""Original InternS2 time-series encoder and FP32 raw signal loader.

Importing this package does not import Torch; callers import `.encoder` or
`.signals` lazily so CPU-only and features-only TrainKit paths stay lightweight.
"""
