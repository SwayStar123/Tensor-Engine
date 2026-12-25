"""Closed-form first-step predictions (PREREG.md), in units of the base lr eta. K = out, IN = in."""
import math

K, IN = 32, 32
CHI = math.sqrt(2 * IN / math.pi)                 # E ||x||_1 / ||x||
S = 2 * math.sqrt((K - 1) / K)                    # sum_k dhat_k sign(d_k) at uniform softmax
A = 1 / math.pi                                   # W_out . dW_down a          (n^0, along dhat)
C = CHI * math.sqrt(2 / math.pi)                  # W_out . dh from dW_in      (n^-1/2, along dhat)
B = math.sqrt(2 / math.pi)                        # dW_out . y0, y0 = h        (n^-1/2, along sign d)
U, V, BC = 1 / math.pi, CHI / math.sqrt(math.pi), 1 / math.sqrt(math.pi)     # control: via W_up, via W_in->W_up, own
STEP2 = math.sqrt(1.999) / 1.9                    # Adam's bias-corrected step two after a zero first gradient


def rms(along: float, sign: float) -> float:
    return math.sqrt((along ** 2 + 2 * along * sign * S + sign ** 2 * K) / K)


def zero_init(n: int) -> float:
    return rms(A + C / math.sqrt(n), B / math.sqrt(n))


def control() -> float:
    return rms(A + U + V, BC)


def up_own_step2() -> float:
    return STEP2 * B / math.sqrt(2)


def slope(n: float) -> float:
    return (math.log(zero_init(2 * n)) - math.log(zero_init(n / 2))) / math.log(4)


if __name__ == "__main__":
    for n in (64, 128, 256, 512, 1024, 2048, 4096):
        print(n, f"{zero_init(n):.4f}", f"local slope {slope(n):.3f}")
    print("asymptote", f"{A / math.sqrt(K):.4f}", "control", f"{control():.4f}", "up own step 2", f"{up_own_step2():.4f}")
    print("fit 64-4096", f"{math.log(zero_init(4096) / zero_init(64)) / math.log(64):.3f}",
          "fit 64-1024", f"{math.log(zero_init(1024) / zero_init(64)) / math.log(16):.3f}")
    for target in (-0.25, -0.1, -0.05):
        n = 2.0
        while slope(n) < target:
            n *= 1.05
        print(f"local slope reaches {target} at n ~ {n:.3g}")
