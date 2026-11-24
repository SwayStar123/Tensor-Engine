"""Probe: the faithful model.py (recurrent SSD) through trace, derive and parameterize."""
import engine_case
from tensor_engine import format_table

out = engine_case.freeze()
print(format_table(out["rules"]))
