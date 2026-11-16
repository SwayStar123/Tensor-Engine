"""Shared helpers for the referee checks: softmax residuals, a PASS/FAIL ledger, z-scores."""
import numpy as np

RESULTS = []


def check(name: str, ok: bool, detail: str) -> bool:
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    return ok


def control(name: str, fired: bool, detail: str) -> bool:
    """A control is a deliberately wrong variant; it must be rejected by the same test."""
    return check(f"control {name}", fired, detail)


def summary() -> None:
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS)} checks, {len(bad)} FAIL" + (": " + "; ".join(bad) if bad else ""))


def softmax(f: np.ndarray) -> np.ndarray:
    e = np.exp(f - f.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def residual(f: np.ndarray, y: int) -> np.ndarray:
    r = softmax(f)
    r[..., y] -= 1.0
    return r


def hess(f: np.ndarray) -> np.ndarray:
    p = softmax(f)
    return np.diag(p) - np.outer(p, p)


def z(mean_a: float, se_a: float, b: float) -> float:
    return abs(mean_a - b) / se_a


def mse(x: np.ndarray) -> tuple[float, float]:
    """Mean and its standard error."""
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
