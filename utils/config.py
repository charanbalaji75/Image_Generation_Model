"""
Canonical configuration module wrapper for Synthetic Facial Expression Generator.
Imports all settings from config.settings to ensure a single source of truth across the project.
"""
import os
import sys

# Silence MediaPipe glog & ABSL C++ telemetry messages
os.environ["GLOG_minloglevel"] = "3"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_logtostderr"] = "0"
os.environ["GLOG_stderrthreshold"] = "3"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
os.environ.pop("HF_TOKEN", None)

try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except Exception:
    pass

from config.settings import *
