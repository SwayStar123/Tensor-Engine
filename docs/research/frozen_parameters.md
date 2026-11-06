# Frozen and pretrained parameters: open work

Done parts are in `docs/done.md` ("T5, LoRA and pretrained graphs", 2026-10-03; "Frozen and pretrained parameters",
2026-10-02): LoRA's A init n^-1 is the maximal one in the limit, free multipliers are pinned, a pretrained weight's
grown part is in `rules.forward`, and fixed-dimension CLT outputs are in the TP limit.

- **Last-block c_out adapter rate.** The last block's c_out adapter (A and B) changes ~n^-1 slower than predicted in
  every LoRA arm, including the fully trained muP null (coordinate checks, findings 2026-10-02): unexplained, narrowed
  by T5. It does not appear in a fresh plain GPT, nor in the toy adapter stack at finite width or in the limit, and a
  CPU-pretrained base was too small and noisy to reproduce it. It needs the GPU bases: decompose its output change per
  coordinate and check outlier coordinates / the last MLP's activation scale (if it is a coordinate effect it is an
  RMS-over-coordinates artefact, not a rate), and the last hidden layer's scale (u) at the end of pretraining;
  `experiments/lora_coord_check.py` reports coordinate concentration.
- **SGD / damped onset.** A math helper gives the conditional leading log-width coefficient for an explicit scalar
  deficit and supplied zero-diagonal two-factor Jacobian (findings 2026-10-22); `seeded.blocks` derives the pair's
  block Jacobian from graph rules (findings 2026-10-30). Open: attach it to `onset.orders`; calibrate shipped-path SGD
  crossings, including the undetermined amplitude/threshold intercept. The required O(1) derivatives remain task
  statistics.
- **Adam / Muon finite-width validation.** Calibrate an Adam curve detector on separate seeds, test removed /
  sign-flipped / step-shuffled / time-shifted nulls, validate the proposed 1/k transient on held-out seeds, derive the
  absent relative correction of a nonzero LLN moment, and validate Muon. TP RMS truncation handles only represented
  relative n^-1/2 CLT fluctuations; unrepresented corrections remain undetermined.
- **Z-dot noise floor.** The limit's Z-dot noise floor hides r^-1/2 effects (order-0 Monte Carlo terms ~ N^-1/2):
  increase V adaptively, or remove the term where parity / independence says it is exactly zero (an unfrozen base's
  W x at a repeated input).
- **Pretrained structure.** The grown part now acts with its pretraining structure; run the Muon / HyperP-to-Adam
  coordinate check (a Muon / HyperP-pretrained base fine-tuned with Adam) in `experiments/pretrained_base_coord.py`.
- **Pretrained lazy LoRA unembed.** Its unembed r^-1/2 change remains under a retained, structurally dependent order-0
  Z-dot estimate: identify independent particle groups for its uncertainty or adapt V before claiming that effect
  resolved.
- **Sphere TP dynamics.** Unsupported: construction rejects every sphere parameter with its name and mode. Enabling
  them requires independent TP-limit / shipped `EngineOptimizer` replicas at several widths and at least three seeds,
  a predeclared statistic and replicate-spread acceptance region, plus power controls for an incorrect retraction and
  width exponent.
