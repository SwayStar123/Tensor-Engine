# Train 2 handoff

Head: this commit, on `claude/train-2-opportunities-uqx3u5` (master f8b108119c merged in 5a71f63005).

Verified:
- Chunked full run on 48dbebc7d8, and a full run on merged head 0daaf42c53 against master 670a577376: no train-only failure.
- Step-2 narrow run on 7d1a8f8a47 (master d805): 65 failed, 13066 passed. All failures are master reds or OOM crashes that pass when rerun.
- Merges with 9c94f1ba45 and 5d69cde94f: core, Lean (default, TwoStepCert, EndToEnd) and all generators clean. The 5d69 merge was reviewed (one must-fix, fixed in e368c0ac34).
- Narrow run on e368c0ac34 (131 files): at 98% when this was written, unclassified (`/home/user/lead/s4`).

Left before landing:
1. Finish and classify the e368c0ac34 run against master 5d69cde94f.
2. The merge of master f8b108119c (5a71f63005) is resolved but not yet:
   - rebuilt (core, Lean, generators, `lean_imports --write`);
   - Opus-reviewed;
   - tested on its overlap test files plus test_behaviour_dump, test_core, test_plants and test_primitive_hooks.
   Its conflicts:
   - softmax_change_audit moved to experiments/;
   - joint_router keeps the train's axis/fan_width;
   - test_feature_softmax uses ray_domain.violations;
   - the test_core FALLBACKS union.
3. Squash-push to master with explicit paths, never force.

Dropped (master superseded, or a per-op rule the operation calculus replaces):
- the copy-recurrence energy witness (O38);
- the train's softmax enclosures;
- mapped_moments / activation_norm (O35);
- act FN / SUBGAUSSIAN_INPUT / NONPOSITIVE_INPUT;
- norm count_dims / param_roles / gradient_support;
- residual base_counts / own_stated;
- Elementwise.orth_of_indepFun;
- the lerp / offset / scale predict tweaks. Master's derived law uses abs(k), so the negative factor is covered.

Kept from master: `affine_lineage.identically_zero` as a Python reader. Moving it into the core is a todo "Later" line.
