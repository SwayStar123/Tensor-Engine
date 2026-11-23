"""The law at the demo's shape (widths 256..2048, V = 50304): each hidden group's logits change, the head's own, the
joint row, and the KDA gate, as functions of the counts.  Closed forms only; nothing fitted."""
import math

C2 = 2 / math.pi
VOCAB = 50304
WIDTHS = (256, 512, 1024, 2048)
PS = (30, 100, 300, 1000, 3000)


def big_r(n_in, m, ip, iv, iq=None):
    return 1 + C2 * (n_in - 1) * ip + C2 * (m - 1) * iv + C2 * (m - 1) * (n_in - 1) * (ip * iv if iq is None else iq)


def writer(n, p, fan=1.0):
    """A stream writer's logits change up to a width-independent constant: lr n^-1, readout n^-1, sqrt(m n_in R)."""
    n_in = fan * n
    return math.sqrt(n * n_in * big_r(n_in, n, 1 / p, 1 / VOCAB)) / n ** 2


def reader(n, p, kappa=1.0):
    """A stream reader (one more random matrix of the stream's width before the head): 1/V_eff = kappa (1/n + 1/V)."""
    return math.sqrt(n * n * big_r(n, n, 1 / p, kappa * (1 / n + 1 / VOCAB))) / n ** 2


def own(n, p):
    """P300: the layer's own action times lr n^-1."""
    return math.sqrt(n * (1 + C2 * (n - 1) / p)) / n


def table(f, label):
    print(f"\n## {label}")
    print("P_eff | slope 256-512 | 512-1024 | 1024-2048 | mean per doubling | value(2048)/value(256)")
    for p in PS:
        v = [f(n, p) for n in WIDTHS]
        s = [math.log2(v[i + 1] / v[i]) for i in range(3)]
        print(f"{p} | " + " | ".join(f"{x:+.3f}" for x in s) + f" | {sum(s) / 3:+.3f} | {v[-1] / v[0]:.3f}")


table(own, "a hidden matrix' own action (P300), lr n^-1: the diagnosis' table")
table(writer, "a stream writer's step read at the logits (m = n_in = n, V_eff = V = 50304, Q = P V)")
table(lambda n, p: writer(n, p, 2.75), "the same, w2 (fan-in 11n/4)")
table(reader, "a stream reader's step read at the logits (structural 1/V_eff = 1/n + 1/V)")
table(own, "the head's own step (P300 with the head's P_eff; its output is the logits)")

print("\n## crossover fans of a stream writer's logits change (kappa = 1): h = pi P/2 - 1 (own action), "
      "n1 = (pi/2)/(1/P + 1/V) (slope -1 -> -1/2), n2 = P + V (slope -1/2 -> 0)")
for p in PS:
    print(f"P_eff {p}: h {math.pi * p / 2 - 1:.0f} | n1 {(math.pi / 2) / (1 / p + 1 / VOCAB):.0f} | n2 {p + VOCAB}")
print("CPU sizes (V = 256): " + "; ".join(f"P_eff {p}: h {math.pi*p/2-1:.0f}, n1 {(math.pi/2)/(1/p+1/256):.0f}, n2 {p+256}" for p in (15, 30, 60, 90)))

print("\n## the joint row: head's own step plus the hidden groups, P_head = P_eff / 2, rho_H = (sum of the hidden groups' "
      "mean squares) / (head's) at width 256; hidden groups as stream writers")
print("P_eff | rho_H | in quadrature: slopes per doubling, value(2048)/value(256) | fully aligned (linear sum): the same")
for p in PS:
    for rho in (0.25, 1.0, 4.0):
        hq, hl = [], []
        for n in WIDTHS:
            head = own(n, p / 2)
            hid = math.sqrt(rho) * own(256, p / 2) * writer(n, p) / writer(256, p)
            hq.append(math.sqrt(head ** 2 + hid ** 2))
            hl.append(head + hid)
        sq = [math.log2(hq[i + 1] / hq[i]) for i in range(3)]
        sl = [math.log2(hl[i + 1] / hl[i]) for i in range(3)]
        print(f"{p} | {rho} | " + " ".join(f"{x:+.3f}" for x in sq) + f", {hq[-1] / hq[0]:.3f} | "
              + " ".join(f"{x:+.3f}" for x in sl) + f", {hl[-1] / hl[0]:.3f}")

print("\n## KDA gate logit at the demo (module init: std (3 fan_in)^-1/2 at the proxy 256, f_down scaled n^-1, f_up fixed "
      "fan-in 64; one base lr): a^2 = D_flat^2 (1 + n_gate / n), n_gate = (pi P_d / 2)(1 + rho_U + rho_R)")
print("rho_U = (sigma_d(256)/sigma_up)^2 (1 + c 63/P_u) = 0.25 (1 + 40.1/P_u); block 0: rho_R = 2 sigma_d(256)^2 = 2/768")
print("P_d | rho_R | n_gate | slopes per doubling 256..2048 | value(2048)/value(256)")
for p in PS:
    for rho_r in (2 / 768, 1.0, 3.0, 10.0, 30.0):
        rho_u = 0.25 * (1 + C2 * 63 / p)
        ng = (math.pi * p / 2) * (1 + rho_u + rho_r)
        v = [math.sqrt(1 + ng / n) for n in WIDTHS]
        s = [math.log2(v[i + 1] / v[i]) for i in range(3)]
        print(f"{p} | {rho_r:.3g} | {ng:.0f} | " + " ".join(f"{x:+.3f}" for x in s) + f" | {v[-1] / v[0]:.3f}")
