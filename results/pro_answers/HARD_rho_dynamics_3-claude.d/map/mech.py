"""Pairs of neighbouring branch factors: per step, the fraction of hidden-update signs that differ, the fraction of
examples whose residual changed sign, alpha (fitted amplitude), off-teacher residual ratio. python mech.py n case seed rho_a rho_b ..."""
import sys, torch, sim
n, case, seed = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
T, eta, L = {"A": (5, 0.3, 16), "E": (20, 0.3, 32)}[case]
rh = [float(v) for v in sys.argv[4:]]
for a, b in zip(rh[:-1], rh[1:]):
    o = sim.run(n, L, eta, T, seed, [a, b])
    J = o["J_big"]
    print(f"rho_in {a:.4f} | {b:.4f}: F = {(J[0]-1)/(L-1):.4f} | {(J[1]-1)/(L-1):.4f}   local F' = {((J[1]-J[0])/(L-1))/(b-a):+.2f}")
    for t in range(T):
        ch = o["chi"][t]
        print(f"   step {t+1}: update signs differing {o['ff'][t]:.3f} (angle/pi of the two gradients {o['ffpred'][t]:.3f})  residual signs differing {float((torch.sign(ch[0]) != torch.sign(ch[1])).float().mean()):.3f}"
              f"  alpha {o['alpha'][t][0]:+.3f} | {o['alpha'][t][1]:+.3f}  off-teacher {o['xi'][t][0]:.3f}  mean f {o['fbar'][t][0]:+.3f}  loss {o['loss'][t][0]:.3f}  cos(prev step) {o['agree'][t-1][0] if t else float('nan'):+.2f}")
