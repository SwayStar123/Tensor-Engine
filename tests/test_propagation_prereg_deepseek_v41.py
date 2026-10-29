"""The derived DeepSeek-V4.1 predictions are frozen (see `tests/test_propagation_prereg.py`)."""
from tests.propagation_prereg_shared import define_frozen_test

define_frozen_test(globals(), "deepseek_v41")
