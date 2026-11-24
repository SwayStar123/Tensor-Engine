# W7 verdict: gnn

Message passing on dense graphs (AdamW). Full agreement; audit: all controls caught.

Engine frozen at `36fae2e31` (origin/master (36fae2e)). Cells: 220 (AGREE 218, EPS_TRAINED_KNOWN 2).

Measurement audit of agreed cells: FALSIFIED 1, HOLDS 17, INCONCLUSIVE 1; planted controls: FALSIFIED, FALSIFIED, FALSIFIED.

Classes: N1 = eps at init where two backward paths cancel at the init state (the gradient is read at the larger path); N2 = SOAP sizes a fused matrix's eps on its smallest row block (Rotated declares no row-block share); N3 = eps_init along depth of a pre-stack parameter the loss reads only through the blocks (class-token read); B2 = eps_trained: the engine's one eps is the first steps' (stated: eps below the trained gradient); EQ = exact symmetry or zero-gradient parameter: same function; CV = convention: eps_init of a fused bias whose row blocks have different gradient scales (a family; the engine takes the smallest block); W = engine right, blind solver wrong.
