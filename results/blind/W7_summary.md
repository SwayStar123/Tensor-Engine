# W7 — blind-differential wave 7 (non-LLM architectures, more optimizers): summary

Engine frozen at `origin/master` (36fae2e31) before any blind agent started. Method: `W7_pipeline/README.md`. Blind
solvers, referees and auditors were fresh cloud sessions with no repository (the lead checked one such session: empty home directory, no git; not recorded as an artefact);
solvers and auditors Opus, referees Fable (`W7_pipeline/RUNNER_RESUME.md`). A separate in-repo normaliser per case compared cell by cell and anonymised
the disputes (A/B by coin). Per-case tables: `W7_<case>/verdict.md`; every disputed cell: `W7_cells.json`
(`python W7_pipeline/verdicts.py` regenerates both). Findings with minimal repros: `W7_findings/`.

## Result

15 cases authored: 13 frozen, 2 refused by the frontend (`mixer`, `moe_ec`). 6476 cells (parameter x coefficient x
axis; eps as `eps_init` and `eps_trained`); 154 disputed, all refereed (152 with a measurement, 2 dead-bias cells by derivation); 19 more are
`eps_trained` cells where the blind `eps_init` equals the engine's eps (the stated departure B2, not refereed).

| case | optimizer | axes | cells | agree | engine loses | B2 known | convention | equivalent | engine wins |
|---|---|---|---|---|---|---|---|---|---|
| unet (diffusion U-Net, FiLM) | AdamW | width, depth | 1280 | 1238 | 9 (B2) | | | 24 | 9 |
| unet_adafactor | Adafactor | width, depth | 1280 | 1247 | | 9 | | 24 | |
| dit (adaLN-Zero) | AdamW | head_dim, heads, depth | 330 | 316 | | | | | 14 |
| dit_ademamix | AdEMAMix | width, depth, batch, duration | 616 | 616 | | | | | |
| vit_ls (LayerScale) | Muon | width, depth | 220 | 202 | 2 (N3) + 1 (B2) | 2 | 1 | | 12 |
| vit_ls_soap | SOAP | width, depth | 220 | 214 | 2 (N2) + 2 (N3) + 1 (B2) | | 1 | | |
| vit_ls_shampoo | Shampoo | width, depth | 220 | 201 | 3 (N3) + 1 (B2) | 2 | 1 | | 12 |
| convnext | Lion | width, depth | 430 | 430 | | | | | |
| resnet_bn (training-mode BN) | SGD + momentum | width, depth, batch | 492 | 489 | | | | 3 | |
| mamba2 (SSD) | AdamW | width, depth | 220 | 200 | 9 (B2) | | | | 11 |
| vae | Adam | width, depth, batch, duration | 728 | 714 | 12 (N1) | 2 | | | |
| gnn (message passing) | AdamW | width, depth | 220 | 218 | | 2 | | | |
| gnn_shampoo | Shampoo | width, depth | 220 | 218 | | 2 | | | |
| mixer (MLP-Mixer) | Shampoo | | refused | | | | | | |
| moe_ec (expert-choice MoE) | AdamW | | refused | | | | | | |

"Agree" includes cells not applicable on both sides (convnext 172: Lion has no eps; dit 15 and dit_ademamix 28:
frozen `pos_embed`). No init, lr or wd cell is an engine loss in this wave: all 42 engine losses are eps cells
(21 in three new classes: 20 eps_init and SOAP's qkv eps_trained; 21 eps_trained = B2). Every case was audited (agreed cells given as claims to a blind
session, three planted wrong controls each; vit_ls twice): all 42 controls were caught (one, vit_ls round 1's head
init, as a convention whose "supported" value was the true one). That head-init control shifted every first-step
gradient, so round 1 returned five agreed eps_init cells as falsified (`W7_vit_ls/audit_round1/`; the auditor
re-measured them at the claims with the control undone); round 2 planted no init control. One control (unet_adafactor `out_norm.weight` eps_init
along depth) was caught only at low confidence. Of the audited agreed cells that are not controls, 245 hold, 10 are
conventions, 13 inconclusive and 3 falsified in the final rounds (`W7_<case>/audit.json`): gnn's falsified cell (and one
of unet_adafactor's conventions) is fallout from a planted init (agreed value measured with the control undone);
vit_ls round 2's `ls1.gamma` and
`norm.weight` eps_trained along width (claimed -1 by both sides, measured -0.69 .. -0.81 at steps 31-101; low
confidence, the auditor names a size-dependent-loss confound) are open, not refereed. The inconclusive ones are
mostly eps_trained cells whose runs did not reach the trained regime (e.g. unet_adafactor `conv1.weight`).

## Engine-loses cells by class

**N1 — eps at init where two backward paths cancel at the init state (12 cells, vae; all high).**
`W7_findings/eps_init_behind_small_heads.md`. The KL term `logvar - exp(logvar)` has derivative `1 - e^u ~ u`, and
`u ~ n^-1/2` at init (head init n^-1). The engine gives the encoder body eps n^-1 and `encoder.logvar.*` n^0 (the
trained values); measured first-step gradient n^-3/2 (-1.48 .. -1.50 +- 0.02; `encoder.norm.weight` -1.58) and n^-1/2 (-0.48 +- 0.02, -0.52 +- 0.04), reaching the
engine's values by ~step 30. Root cause (probe-verified): a tensor's gradient is the max over its consumers'
contributions (`solve._backward_sweep`), each path Theta(1) at init, so every reading `solve.eps_readings` takes
the minimum of equals the trained one. Minimal repro: one trunk, one small-init head, loss `sum(exp(u) - u)`
(trunk engine n^-1, measured -1.50 +- 0.03); controls `exp(u)` and `u ** 2` alone are right. `stated.txt` does state the
assumption that fails (`correlated operands do not cancel`, listing `sub_2`), but nothing ties it to these eps cells,
and the engine's eps rule (the run's smallest gradient) is not met.

**N2 — SOAP sizes a fused matrix's eps on its smallest row block (2 cells, vit_ls_soap; high).**
`W7_findings/soap_fused_qkv_eps.md`. Fused `qkv.weight` eps along width: SOAP n^-1/4, while the engine's own Muon
and Shampoo tables give n^1/4 and n^1/2; measured +0.24 +- 0.03 at init, +0.24 .. +0.31 trained (repro +0.29 +- 0.03;
query rows alone -0.23). Root cause (probe-verified): `calculus.Rotated` declares no `row_blocks`, so
`solve.eps_readings` treats the shared-basis matrix as per-entry and takes the minimum over row slices; setting
`row_blocks = SPANNED` in the probe process alone gives n^1/4 with every other cell unchanged. On the shipped
executor the mis-sized eps shows as a width drift of qkv's update between refreshes (+0.43, `stale_eigenbasis.md`).

**N3 — eps_init along depth of a pre-stack parameter the loss reads only through the blocks (7 cells, the three ViT
cases; 2 high, 5 medium).** `W7_findings/prestack_depth_eps.md`. With a class-token read, `patch_embed.*` (and the
patch rows of `pos_embed`) get gradient only through L branches of size 1/L, incoherent at init: L^-1/2 (-0.46 ..
-0.51; Shampoo's matrix statistic -1.02); the engine gives L^0 under every optimizer (also Adam in the repro). The
slope drifts toward the agreed trained 0 without reaching it in the runs (-0.16 at step 8, -0.12 .. -0.19 at step
20, -0.16 .. -0.29 at steps 31-40). Probe-verified: the engine's answer does not depend on the
read (class token or mean; with a mean read it is right). Hypothesis: one gradient scale per tensor for all
positions; the incoherent depth sum (`solve._repeated_reads`) covers a non-stream tensor every block reads and the stream's
start, not the other stream tensors, which is why gnn's `edge_encoder` carries L^-1/2.

**B2 — eps_trained: the engine's one eps is the first steps' (21 refereed cells + 19 known; stated by the engine,
`eps below the trained gradient`).** Wave 6's class, now separated by the two eps cells: where the two readings
differ the engine takes the init one and wins that cell (mamba2 9, unet 9). Measured trained exponents: unet q / k
n^-3/4 (engine -5/4; -0.68 .. -0.75 at steps 400-600); mamba2 B / C path n^0 (engine -1, -3/2) and dt path n^-1
(engine -2); fused `qkv.bias` n^-3/4 in all three ViT cases (engine -5/4; neither side in two of them). Not a new bug;
the wave adds the trained values.

## Convention / equivalent / engine wins

- Convention (3): fused `qkv.bias` eps_init along width in the three ViT cases: value rows -0.73 .. -0.80, query rows
  -1.20 .. -1.30; the engine's -5/4 is the query-row end of a family [-5/4, -3/4]. The SOAP referee ruled convention
  and found the text supports -3/4 better; the Muon and Shampoo referees ruled for the engine (medium, low) while
  calling the cell a family, so the lead classes all three alike.
- Equivalent (51): `attn.k.bias` in the U-Net (48: zero gradient by softmax shift; the engine says untrained, the blind
  side copied q.bias); resnet's stem conv before a training-mode BatchNorm (3: exact scale gauge, trajectories equal to
  1e-11 with the stem BN eps set to 1e-12; at the source's 1e-5 only the engine's member keeps the eps ratio
  size-independent; the engine declares no family).
- Engine wins (58):
  - Fused q/k/v and output projection: DiT 14 (8 high; its 6 eps cells medium and following from the init verdict),
    Muon ViT 12, Shampoo ViT 12 (medium). The blind schemes are stable but lazy (value path decays n^-0.3 .. n^-0.5).
    All three referees note the engine's q / k / v coordinates are n^-1/4 at init, against a literal "hidden
    coordinates Theta(1) at init"; they chose maximal update, and the Shampoo referee says the literal reading makes
    the group a convention. The Shampoo prompt also gave "the q, k and v row slices have comparable spectra" as a
    fact of the task (the engine's stated `row-block spectra comparable`, translated by the author; absent from the
    SOAP prompt): it is false under the blind scheme and the referee used it, so those 12 wins are weaker than the
    Muon case's, which had no such premise.
  - mamba2 11 (medium): B / C readout init n^-1 (2), and 9 eps_init cells that follow from it (each side's eps matches
    the measurement under its own init; the blind solver had declared the init open in [-1, -1/2]). A literal
    "hidden Theta(1) at init" reading would favour the blind init.
  - U-Net q / k eps_init 9 (medium): -1.13 .. -1.31 over steps 2-30, but the agreed `v.weight` control is also steep
    (-1.15 .. -1.26), so relative to it q / k sit at 0 .. -0.16 against the predicted -0.25.
- No disputed cell beyond the 19 known B2 ones: convnext (Lion), dit_ademamix (batch and duration included; the
  solver did not test those numerically), gnn, gnn_shampoo; unet_adafactor apart from the dead bias.

## Checked and not a finding

`W7_findings/stale_eigenbasis.md`: five blind agents reported SOAP / Shampoo updates growing ~n between the 10-step
refreshes. On the shipped executor this reproduces only at negligible eps (the regime `eigenbasis_diagonal_gradient`
excludes); with eps sized at the base width and moved by the engine's rule the update is width-flat (Shampoo +0.03;
SOAP flat except qkv = N2). Unverified between the two eps settings and past width 256.

## Frontend crashes and refusals (`W7_findings/frontend.md`: every entry checked against its repro log)

2 of 15 cases refused outright, 11 of 13 frozen cases needed concessions (mamba2 9, unet 6). `frontend.md` covers the
13 cases of the first session; the two Shampoo cases (`author_notes.md`) added no class. 4 crash classes, 21
refusal classes, 2 report crashes:

- Crashes: C1 attention traced along width and heads together (`ValueError: term 0 of 2 (expected 1)`; DiT froze in
  (head_dim, heads) coordinates); C2 `F.layer_norm` with a runtime shape (`TypeError: object of type 'Node' has no
  len()`); C3 product of two broadcast operands (wave 6's, still open); C4 the graph check runs a conv on the wrong
  layout (wave 6's, still open; mamba2, DDPM attention).
- Report: U1 `derivation.undetermined()` raises `cannot capture final desiderata` in 7 of 13 frozen cases (6 of `frontend.md`'s 11, plus vit_ls_shampoo; adaLN-Zero,
  FiLM, fused QKV; optimizer-independent); U2 an `AttributeError` in `uniqueness.effects_at` under Muon.
- Refusals that blocked or bent a named architecture: R21 expert-choice routing in every form (case refused); R20
  token mixing (case refused, deliberate); R2 a head split after any broadcast modulation or conv layout (DiT's
  modulated attention, DDPM's fused QKV); R9 depth-stack discovery (U-Net skip per block, flat numbered lists, a
  stage's distinct first block); R5 / R6 `exp(dt A)` (wave 6's, still open; softplus replaced by sigmoid, A_log
  constant); R12 a fused projection that is not a power law in width (Mamba-2's in_proj); R1 ops on non-token layouts
  (channels-first LayerNorm, FiLM's scalar add); R4 a hand-written random draw (VAE noise as an input, no label
  dropout); R17 batch-mean loss; R19 SOAP with a declared spread (wave 6's, still open).
- Wave 6 items fixed: timm's fused-QKV reshape / permute / unbind traces (vit_ls froze with no concession).
- Engine-output oddities authors noted (not judged; `frontend.md`): `[conflict]` lints ("no stable parameterization
  exists") beside a produced table in dit and unet; a tuple return silently dropping the second loss term (vae);
  `full_rank_gradient` stated where uses < fans.

## Limits

- One solver per case; referee sessions were short (minutes, per the runners' reports) and some verdicts are medium on pre-asymptotic slopes (N3's
  five medium cells, mamba2's init). B2's trained exponents depend on the referee's task and base lr.
- Several blind agents departed from the stated optimizer in trained runs (per-step refresh: SOAP solver, Shampoo
  referee and auditor, gnn_shampoo auditor; the Shampoo referee also fixed eps at 1e-6 of the top eigenvalue, so its
  training runs never used the disputed eps exponents). The SOAP referee and auditor kept the 10-step refresh.
- A premise taken from the engine's stated assumptions can favour the engine's scheme (the Shampoo row-slice
  premise above); authors should give only premises that hold under any admissible scheme.
- Concessions changed several architectures (U-Net skips, Mamba-2's dt and A, VAE loss form): the tables are for the
  frozen `model.py`, not the reference implementations.
- Pipeline: `freeze.py` called `export_rules` without `training=` (three `rules.json.error`; tables unaffected);
  controls on an init cell contaminate other audited cells (avoided in vit_ls round 2).
