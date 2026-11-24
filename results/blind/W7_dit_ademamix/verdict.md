# W7 verdict: dit_ademamix

DiT under AdEMAMix with batch and duration. Full agreement; the blind solver did not test the batch / duration cells numerically.

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 616 (AGREE 588, NA_BOTH 28).

Measurement audit of agreed cells: CONVENTION 1, FALSIFIED 3, HOLDS 16.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: a fused tensor whose row blocks have different gradient scales; W = engine right, blind solver wrong.
