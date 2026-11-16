Break-it probes for PR #271 (run from the repo root: `PYTHONPATH=. python breakit/p1.py`).
- p1/p2: `structural.gradients` zero verdicts checked against autograd at 20 fresh points (UNSOUND = proved-zero entries autograd finds nonzero).
- p3: cumprod past a fixed zero (open entries).
- p4: route k=1 normalised: executed score-gradient residues where `structural` proves zero.
- qkv: `validate.dense_gradient_support` on corpus models (`python breakit/qkv.py hf_gpt2 timm_vit hf_vit`).
- bis.sh: `git bisect run` script that found 8d8ec0821 (#135) as the first bad commit for test_lint_demo[hf_mixtral].
