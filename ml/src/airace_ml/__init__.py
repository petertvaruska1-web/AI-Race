"""AI Race's machine-learning side: the model, its training, its measurements and the helper."""

import os
import sys

# On a Mac, an operation that the Apple chip's GPU lacks runs on the processor instead of stopping
# the work. torch reads this once, when it loads, so it is set before anything imports torch.
if sys.platform == "darwin":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
