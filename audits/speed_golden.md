# Slice: test_behaviour_dump.py + test_lineage.py (no engine or test change yet)

Real cost (train 13, `audits/real_unit_seconds_train13.json` on cl-audit-reports): golden 3,246 s (largest unit
replica_kimi_k3_hyperp 897 s), lineage 1,779 s; total 5,025 s, 5x target <= 1,005 s. Not reachable without weakening:

- **Golden = independent derivations.** Replica shards ~2,400 s (kimi_hyperp 897, deepseek muon/dual/headwise ~350
  each); they are the release replicas' frozen-rules check (CLAUDE.md), no surviving check covers them. No duplicate
  derivation exists across shards or other tests (grid defaults already come from the shared per-run build). One
  process deriving deepseek_v41 under adam then muon: 287 s then 267 s (7% shared); trace 28 s; `parameterize` x8 ~4 s.
  A persistent content-hash cache cannot help the gate: any engine edit invalidates every entry.
- **Engine profile (py-spy, kimi_hyperp, 620 s on a 4-vCPU VM): flat.** derive_for 97.5%; top self: core `request`
  4.6%, `highs_status` 3.7%, hashing ~2%. Subtrees: `_sampled_readers` 196 s (32%): 6 sampled MoE mu rules
  (w_gate/w_in/w_out, layers 0 and 1) -> 2^6 = 64 full re-evaluations, all distinct (each rule's per-axis product
  differs from its min-envelope, so no exact memo); onset `_recurrence` / eps readings ~28% (mostly inside it).
- **Lineage = calibrated Monte Carlo.** Top units are `_grows_as`: 256 draws (64 left a 3.3 sigma null miss) at
  c = b = 256, float64. mix cases: 42% redrawing a 256 x 131,072 table; bias cases: 62% forward (linear/einsum/bias).
  Fewer draws, smaller sizes or float32 weaken the calibrated check; every parametrization is a distinct structure.

Principled routes (owner decisions or theory work, not test edits):
1. A proved layer-symmetry reduction in `solve._sampled_readers` (identical layer-0/1 rules: k 6 -> 3, 64 -> 8
   evaluations): ~-30% on kimi_hyperp, the one unit at the cap. Then the onset recurrence.
2. Run the replica shards only in the train/full suite, not in every central-edit gate (a coverage trade for the owner).
3. Exact execution speedups for lineage (row gather before the multiplier, in-place draw scaling): ~10-20% on a few
   units, touches the engine.
