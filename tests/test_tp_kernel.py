import pytest
import torch

from tensor_engine.tp.kernel import KernelDynamics, mlp_kernels


def _relu(x):
    return x.clamp_min(0)


def _relu_prime(x):
    return (x > 0).to(x.dtype)


def test_relu_kernel_and_sgd_response_run_for_hundreds_of_steps():
    x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=torch.float64)
    layers = mlp_kernels(x, 3, _relu, _relu_prime, quadrature=48)
    trace = KernelDynamics(layers, 0.2).squared_loss(torch.zeros(3, dtype=x.dtype),
                                                    torch.tensor([1.0, -1.0, 0.5], dtype=x.dtype), 300)
    assert trace.outputs.shape == (301, 3)
    assert torch.isfinite(trace.outputs).all()
    target = torch.tensor([1.0, -1.0, 0.5], dtype=x.dtype)
    transition = torch.eye(3, dtype=x.dtype) - 0.2 * layers[-1].tangent / 3
    torch.testing.assert_close(trace.outputs[-1] - target, torch.linalg.matrix_power(transition, 300) @ -target)
    assert torch.linalg.vector_norm(trace.outputs[-1] - target) < torch.linalg.vector_norm(target)
    expected = -0.2 * layers[-1].tangent / 3
    torch.testing.assert_close(trace.responses[1, 0], expected)
    torch.testing.assert_close(trace.responses[2, 1], expected)
    torch.testing.assert_close(trace.responses[2, 0],
                               (torch.eye(3, dtype=x.dtype) + expected) @ expected)


def test_residual_kernel_recursion_and_explicit_closure_errors():
    x = torch.tensor([[1.0, 0.5], [-0.25, 1.0]], dtype=torch.float64)
    plain = mlp_kernels(x, 2, torch.tanh, lambda z: 1 - torch.tanh(z).square(), quadrature=40)
    residual = mlp_kernels(x, 2, torch.tanh, lambda z: 1 - torch.tanh(z).square(),
                           quadrature=40, residual_scale=0.3)
    assert not torch.allclose(plain[-1].covariance, residual[-1].covariance)
    torch.testing.assert_close(residual[1].covariance,
                               residual[0].covariance + 0.3 ** 2 *
                               mlp_kernels(x, 1, torch.tanh, lambda z: 1 - torch.tanh(z).square(),
                                           quadrature=40)[1].covariance)
    with pytest.raises(NotImplementedError, match="optimizer 'adam'.*joint law"):
        KernelDynamics(plain, 0.1, optimizer="adam")
    with pytest.raises(NotImplementedError, match="feature-learning SGD"):
        KernelDynamics(plain, 0.1, feature_learning=True)
