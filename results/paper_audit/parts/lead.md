# Lead: papers outside the clusters (attnres, kimi_k2, kimi_k3)

kimi_k2 and kimi_k3 notes record no paper error (§9a: "No contradiction relevant..."); nothing to audit.

| ID | Paper | Our claim | Source quote | Class | Fixed in latest? | Safety | Footnote sentence |
|---|---|---|---|---|---|---|---|
| attnres-9a-1 | AttnRes, arXiv 2603.15031 (v1 = latest, only version) | docs/papers/attnres.md §9a: Block AttnRes compute stated as "O(L^2) to O(N^2)"; each of L layers attends over ≤ N+1 sources, so O(LNd) ("SUSPECTED") | `3-attnres.tex:77` "memory reduces from $O(L)$ to $O(N)$ and computation from $O(L^2)$ to $O(N^2)$"; vs `7-related.tex:28` "a block structure reducing cost from $O(L^2)$ to $O(LN)$" | typo/notation slip (internally inconsistent; the related-work line gives the correct O(LN); O(N^2) holds only per block-boundary query set, not for all L layers) | no (single version) | do not mention | The Efficiency paragraph's O(N^2) depth-attention cost reads as per-token over all layers; counting one query per layer over at most N+1 block summaries gives O(LN), as the paper's related-work section states. |

Correction to our files: `docs/papers/attnres.md` §9a should cite `7-related.tex:28`, where the paper itself states O(LN), and downgrade "SUSPECTED source issue" to "internal inconsistency (the paper's §7 has the right count)". Its anchor "[ar:77-78]" is `3-attnres.tex:77` (one line in v1).
