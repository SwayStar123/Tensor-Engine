import numpy as np
import pytest

from tensor_engine.step_constants import Stat, product_stat, table_scaled
from tensor_engine.use_kernels import Uses, coherence, dense


class _Context:
    def uses_of(self, stat):
        return stat.uses

    def pair_correlation(self, stat):
        return float(np.mean(stat.uses.across))


def test_composed_tables_keep_exact_between_sequence_covariance():
    base_uses = Uses(np.eye(3), 0.4)
    base = Stat(2.0, uses=base_uses)
    first = np.array([[1.0, 2.0], [3.0, -1.0], [0.5, 4.0]])
    second = np.array([[2.0, -1.0], [0.25, 3.0], [-2.0, 0.5]])

    actual = table_scaled(_Context(), table_scaled(_Context(), base, first), second)
    product = first * second
    power = np.mean(product ** 2)
    gram = np.mean(product[:, None, :] * product[None, :, :], axis=2) / power

    assert actual.rms == pytest.approx(base.rms * np.sqrt(power))
    assert actual.uses.within == pytest.approx(base_uses.within * gram)
    assert actual.uses.across == pytest.approx(0.4 * gram)
    independent_projection = Uses(actual.uses.within, float(np.mean(actual.uses.across)))
    assert not np.isclose(
        coherence(independent_projection, Uses(np.eye(3), 0.0), batch=2).shared,
        coherence(actual.uses, Uses(np.eye(3), 0.0), batch=2).shared,
    )
    assert dense(actual.uses, 2)[0, 3] == pytest.approx(0.4 * gram[0, 0])


def test_zero_power_table_is_rejected_without_resetting_metadata():
    stat = Stat(1.0, share=0.25, mixed=True, uses=Uses(np.eye(2), 0.0))
    with pytest.raises(ValueError, match="zero mean-square multiplier"):
        table_scaled(_Context(), stat, np.zeros((2, 3)))


def test_product_backward_preserves_matrix_across_kernel():
    gradient_across = np.array([[0.2, 0.4], [0.6, 0.8]])
    factor_across = np.array([[0.5, -0.25], [0.75, 1.0]])
    gradient = Stat(2.0, uses=Uses(np.eye(2), gradient_across))
    factor = Stat(3.0, uses=Uses(np.eye(2), factor_across))

    actual = product_stat(_Context(), gradient, factor)
    expected = gradient_across * factor_across

    assert actual.uses.across == pytest.approx(expected)
    assert actual.rho_across == pytest.approx(float(np.mean(expected)))
    assert np.ndim(actual.rho_across) == 0
