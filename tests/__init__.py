import pytest

pytest.register_assert_rewrite("tests.step_constants_cases")
pytest.register_assert_rewrite("tests.frontier_replicas_shared")
pytest.register_assert_rewrite("tests.first_step_mhc_cases")
pytest.register_assert_rewrite("tests.primcheck_audit")
pytest.register_assert_rewrite("tests.tp_kappa_helpers")
pytest.register_assert_rewrite("tests.fuzz_understate_helpers")
