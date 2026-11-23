# P420 verdict: llama_soap_default

Llama under the shipped SOAP (rank read off the graph: 64 tokens per step). The declared spread is refused (P420_llama_soap/REFUSED.md). The referee's main run used its own rules for the other parameters and base std 1/sqrt(32).

Engine frozen at `10bb50fd5` (origin/cl-train-v43). Cells: 96 (AGREE 94, DIFF 2).

| cell | engine | blind | referee | conf. | measured | class |
|---|---|---|---|---|---|---|
| `blocks.*.attn.q.weight / eps / width` | -1/4 | 1/4 | blind | medium | init -0.231 +- 0.030; after 20 steps +0.351 +- 0.102 | B2 |
| `blocks.*.attn.k.weight / eps / width` | -1/4 | 1/4 | blind | medium | init -0.233 +- 0.032; after 20 steps +0.287 +- 0.140 | B2 |

Classes: B1 = post-norm block: depth factor missing on the second branch and on the post-add norms; B2 = eps sized at the first step's gradient where training raises the gradient's scale; B3 = eps of a score-bias table shared by L blocks misses the sum over the blocks; G1 = exact width gauge (tied table / stream scale against the norm gain before the head); the engine's member rescales a constant-initialised gain; EQ = exact symmetry or zero-gradient parameter: same function; W = engine right, blind solver wrong.
