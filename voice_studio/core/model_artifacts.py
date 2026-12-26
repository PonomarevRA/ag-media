"""Pinned file identities shared by installation, calibration and model execution.

Keep this module data-only. Checking a manifest must not initialize a detector
or create an inference worker. GigaAM file order is part of the worker protocol.
"""

DEPTH_PARTS = ("vision", "depth-anything-v2-small-q4f16.onnx")
DEPTH_SHA256 = "eca72971aea64216d767c70c534160de53b5435b588d362bac6dbd5a73f9bf1e"
DEPTH_BYTES = 19_126_267

EXPRESSION_SHA256 = "4f61307602fc089ce20488a31d4e4614e3c9753a7d6c41578c854858b183e1a9"

GIGAAM_ENCODER = "v4_rnnt_encoder.int8.onnx"
GIGAAM_ADVANCE = "v4_rnnt_advance.onnx"
GIGAAM_VOCAB = "v4_rnnt_e2e_vocab.txt"
GIGAAM_FILES = (GIGAAM_ENCODER, GIGAAM_ADVANCE, GIGAAM_VOCAB)
