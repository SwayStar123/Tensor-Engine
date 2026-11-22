theory implementation run on 64 subsets x 2 tests: 11s (includes this prototype's oracle)

| theory test | certified but moving (violations) | certified / invariant pairs | missed |
|---|---:|---:|---:|
| AW (affine witness, single piece) | none  | 42 / 128 | 86 |
| L (lifted) | none  | 128 / 128 | 0 |

Inclusion-minimal supports:

| field | ORACLE | AW | L |
|---|---|---|---|
| sigma[W_in] | PB | PB | PB |
| mu[W_in] | ET | PBET | ET |
| mu[b_in] | {} | PB | {} |
| sigma[W_h1] | TV | PBTV | TV |
| mu[W_h1] | TU | PBTUV | TU |

L misses 0 invariant pairs, e.g. []
