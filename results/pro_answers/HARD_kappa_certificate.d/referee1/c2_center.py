"""Referee1 C2: E D (distinct Zipf targets in 32 draws over K) and the claimed centre E(K - 1 - D)/K; P_c and the
expected cross-row coincidences per replica vs B (uniform ids over K = 50304, P = 32), exact in mpmath."""
import mpmath as mp
mp.mp.dps = 30
for K in (50304, 512):
    H = mp.fsum(1 / mp.mpf(i) for i in range(1, K + 1))
    ED = mp.fsum(1 - (1 - 1 / (i * H)) ** 32 for i in range(1, K + 1))
    print(f"K={K}: H_K={mp.nstr(H, 10)} E D={mp.nstr(ED, 8)} centre E(K-1-D)/K={mp.nstr((K - 1 - ED) / K, 8)} "
          f"b0 bound (512/pi)(1+D/K)/((1-D/K)K) at D=E D: {mp.nstr((512/mp.pi)*(1+ED/K)/((1-ED/K)*K), 5)}")
K = 50304
for P in (32,):
    for B in (1, 2, 4, 16, 64, 256):
        N = B * P
        pairs = mp.mpf(N) ** 2 / K
        # P(no cross coincidence) = E_d (1 - d/K)^N, d = distinct ids of the step rows: exact via occupancy recursion
        dist = [mp.mpf(0)] * (N + 1)
        dist[0] = mp.mpf(1)
        for t in range(N):
            new = [mp.mpf(0)] * (N + 1)
            for d in range(t + 1):
                if dist[d]:
                    new[d] += dist[d] * d / K
                    new[d + 1] += dist[d] * (K - d) / K
            dist = new
        p0 = mp.fsum(dist[d] * (1 - mp.mpf(d) / K) ** N for d in range(N + 1))
        held_hit = 1 - mp.fsum(dist[d] * (1 - mp.mpf(d) / K) for d in range(N + 1))
        distinct_all = K * (1 - (1 - mp.mpf(1) / K) ** (2 * N))
        print(f"B={B:4d}: E[#cross pairs]={mp.nstr(pairs, 6)}  P_c=P(>=1 shared id)={mp.nstr(1 - p0, 6)}  "
              f"P(a held token's id is a step id)={mp.nstr(held_hit, 6)}  E distinct ids in 2BP columns={mp.nstr(distinct_all, 6)}")
