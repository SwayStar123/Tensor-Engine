# Disputed cells: vitmoe

Exponents are per axis (width n, depth L, experts N) of the coefficient relative to its base value. Cells marked
DISPUTED differ between claim A and claim B; the other cells of each group are context. Cell ids are
`<parameter>|<coefficient>|<axis>`.

## Linked group — Group 1: attention query / key (q.weight, q.bias, k.weight, k.bias)

Format: `cell id`: A value / B value [status].

- `blocks.*.attn.q.weight|init_std|width`: A -3/4 / B -3/4 [context, agree]
- `blocks.*.attn.q.weight|init_std|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|init_std|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|lr|width`: A -5/4 / B -5/4 [context, agree]
- `blocks.*.attn.q.weight|lr|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|eps|width`: A -5/4 / B -3/4 [DISPUTED]
- `blocks.*.attn.q.weight|eps|depth`: A -1 / B -1 [context, agree]
- `blocks.*.attn.q.weight|eps|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|wd|width`: A 5/4 / B 5/4 [context, agree]
- `blocks.*.attn.q.weight|wd|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.weight|wd|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.bias|init_std|width`: A zero / B zero [context, agree]
- `blocks.*.attn.q.bias|init_std|depth`: A zero / B zero [context, agree]
- `blocks.*.attn.q.bias|init_std|experts`: A zero / B zero [context, agree]
- `blocks.*.attn.q.bias|lr|width`: A -1/4 / B -1/4 [context, agree]
- `blocks.*.attn.q.bias|lr|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.bias|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.bias|eps|width`: A -5/4 / B -3/4 [DISPUTED]
- `blocks.*.attn.q.bias|eps|depth`: A -1 / B -1 [context, agree]
- `blocks.*.attn.q.bias|eps|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.bias|wd|width`: A 1/4 / B 1/4 [context, agree]
- `blocks.*.attn.q.bias|wd|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.q.bias|wd|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|init_std|width`: A -3/4 / B -3/4 [context, agree]
- `blocks.*.attn.k.weight|init_std|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|init_std|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|lr|width`: A -5/4 / B -5/4 [context, agree]
- `blocks.*.attn.k.weight|lr|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|eps|width`: A -5/4 / B -3/4 [DISPUTED]
- `blocks.*.attn.k.weight|eps|depth`: A -1 / B -1 [context, agree]
- `blocks.*.attn.k.weight|eps|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|wd|width`: A 5/4 / B 5/4 [context, agree]
- `blocks.*.attn.k.weight|wd|depth`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.weight|wd|experts`: A 0 / B 0 [context, agree]
- `blocks.*.attn.k.bias|init_std|width`: A zero / B zero [context, agree]
- `blocks.*.attn.k.bias|init_std|depth`: A zero / B zero [context, agree]
- `blocks.*.attn.k.bias|init_std|experts`: A zero / B zero [context, agree]
- `blocks.*.attn.k.bias|lr|width`: A not applicable (no optimizer step) / B -1/4 [DISPUTED]
- `blocks.*.attn.k.bias|lr|depth`: A not applicable (no optimizer step) / B 0 [DISPUTED]
- `blocks.*.attn.k.bias|lr|experts`: A not applicable (no optimizer step) / B 0 [DISPUTED]
- `blocks.*.attn.k.bias|eps|width`: A not applicable (no optimizer step) / B -3/4 [DISPUTED]
- `blocks.*.attn.k.bias|eps|depth`: A not applicable (no optimizer step) / B -1 [DISPUTED]
- `blocks.*.attn.k.bias|eps|experts`: A not applicable (no optimizer step) / B 0 [DISPUTED]
- `blocks.*.attn.k.bias|wd|width`: A not applicable (no optimizer step) / B 1/4 [DISPUTED]
- `blocks.*.attn.k.bias|wd|depth`: A not applicable (no optimizer step) / B 0 [DISPUTED]
- `blocks.*.attn.k.bias|wd|experts`: A not applicable (no optimizer step) / B 0 [DISPUTED]

- Claim A: blocks.*.attn.k.bias: declares this parameter has exactly zero gradient (a per-head shift of all keys cancels in the softmax), so it receives no optimizer step and its lr / eps / wd are not applicable.
- Claim B: blocks.*.attn.k.bias: declares this parameter has exactly zero gradient (a per-head shift of all keys cancels in the softmax), so any lr / eps / wd exponents are admissible; the listed values are its chosen member.
- Claim B: q / k split: declares the split of the attention-logit scale between q and k open (q coordinates n^-a, k coordinates n^-(1/2-a), a in [0, 1/2]; width exponents q.weight init -1/2-a, lr -1-a, wd 1+a, eps -1+a; k.weight init -1+a, lr -3/2+a, wd 3/2-a, eps -1/2-a) and picks a = 1/4.

## Linked group — Group 2: MoE router (moe.router.weight)

Format: `cell id`: A value / B value [status].

- `blocks.*.moe.router.weight|init_std|width`: A -1 / B -1 [context, agree]
- `blocks.*.moe.router.weight|init_std|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|init_std|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|lr|width`: A -1 / B -1 [context, agree]
- `blocks.*.moe.router.weight|lr|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|eps|width`: A -1/2 / B 0 [DISPUTED]
- `blocks.*.moe.router.weight|eps|depth`: A -1 / B -1 [context, agree]
- `blocks.*.moe.router.weight|eps|experts`: A -1/2 / B -1 [context, inside the declared open family]
- `blocks.*.moe.router.weight|wd|width`: A 1 / B 1 [context, agree]
- `blocks.*.moe.router.weight|wd|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|wd|experts`: A 0 / B 0 [context, agree]

- Claim B: blocks.*.moe.router.weight: declares its width init exponent open (any value <= -1, including zero init) and picks -1.
- Claim B: blocks.*.moe.router.weight (also moe.up, moe.down): declares the experts exponent of eps open between -1 and 0 (-1/2 for a steady-state reading of the second moment) and pick -1.
