"""DeepSeek-V4.1-Flash replica: the Muon derivation and the model's own optimizer assignment (see
`test_frontier_replicas.py`)."""

from tests import frontier_replicas_shared as shared


shared.define_tests(globals(), "deepseek_v41_muon")
