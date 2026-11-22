"""sim3.py reproduces round 2's sim.py exactly (same random numbers), for Q/K-free, sign-Q/K and eps-Q/K runs."""
import torch, sim, sim3
n, S, L, c = 300, 4, 4, 1.5 / 4
par = dict(sV=1.1, sO=.9, etaV=.4, etaO=.5, s1=1.2, s2=1.3, eta1=.5, eta2=.7)
chi = (1., -.5, 2., 1.)
for kinds in (['a'] * L, ['am'] * L, ['m'] * L):
    h1 = sim.embed(n, S, .3, 1.0, 1)
    assert torch.equal(h1, sim3.embed(n, S, .3, 1.0, 1))
    a = sim.run(n, kinds, c, h1, chi, par, 1)['rho']
    b = sim3.run(n, kinds, c, h1, chi, par, 1)[0]['rho']
    print(kinds[0], 'no Q/K', a, b)
    if 'a' in kinds[0]:
        for eps in (0.0, c * n ** -1.5):
            a = sim.run(n, kinds, c, h1, chi, par, 1, qk=dict(sQ=1., sK=1., etaQ=.5, etaK=.5, eps=eps))['rho']
            b = sim3.run(n, kinds, c, h1, chi, par, 1, qk=dict(sQ=1., sK=1.), modes=[dict(etaQ=.5, etaK=.5, eps=eps), None])
            print(kinds[0], 'Q/K eps', eps, a, b[0]['rho'], 'frozen', b[1]['rho'])
