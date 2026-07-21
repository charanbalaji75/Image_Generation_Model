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
os.environ.pop("HF_TOKEN", None)

try:
    import absl.logging
    absl.logging.set_verbosity(absl.logging.ERROR)
except Exception:
    pass

# Suppress low-level C++ stderr telemetry prints at OS file descriptor level
try:
    if sys.stderr and hasattr(sys.stderr, "fileno"):
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
except Exception:
    pass

from config.settings import *
