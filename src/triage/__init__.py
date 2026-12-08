"""Intent routing for banking customer messages."""

import os

# Set before any Hugging Face library is imported. Without the first line, transformers
# fetches optional GPU code from the Hub while running, which this project does not need.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
