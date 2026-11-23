# Disputed cells: vitmoe (round 2)

Exponents are per axis (width n, depth L, experts N) of the coefficient relative to its base value. Cells marked
DISPUTED differ between claim A and claim B; the other cells of the group are context. Cell ids are
`<parameter>|<coefficient>|<axis>`.

## Linked group — MoE eps along the experts axis (moe.router.weight, moe.up, moe.down)

Format: `cell id`: A value / B value [status].

- `blocks.*.moe.router.weight|init_std|width`: A -1 / B -1 [context, agree]
- `blocks.*.moe.router.weight|init_std|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|init_std|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|lr|width`: A -1 / B -1 [context, agree]
- `blocks.*.moe.router.weight|lr|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|eps|width`: A -1/2 / B 0 [context, differs (refereed separately)]
- `blocks.*.moe.router.weight|eps|depth`: A -1 / B -1 [context, agree]
- `blocks.*.moe.router.weight|eps|experts`: A -1/2 / B -1 [DISPUTED]
- `blocks.*.moe.router.weight|wd|width`: A 1 / B 1 [context, agree]
- `blocks.*.moe.router.weight|wd|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.router.weight|wd|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.up|init_std|width`: A -1/2 / B -1/2 [context, agree]
- `blocks.*.moe.up|init_std|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.up|init_std|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.up|lr|width`: A -1 / B -1 [context, agree]
- `blocks.*.moe.up|lr|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.up|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.up|eps|width`: A -1 / B -1 [context, agree]
- `blocks.*.moe.up|eps|depth`: A -1 / B -1 [context, agree]
- `blocks.*.moe.up|eps|experts`: A -1/2 / B -1 [DISPUTED]
- `blocks.*.moe.up|wd|width`: A 1 / B 1 [context, agree]
- `blocks.*.moe.up|wd|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.up|wd|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.down|init_std|width`: A -1/2 / B -1/2 [context, agree]
- `blocks.*.moe.down|init_std|depth`: A -1 / B -1 [context, agree]
- `blocks.*.moe.down|init_std|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.down|lr|width`: A -1 / B -1 [context, agree]
- `blocks.*.moe.down|lr|depth`: A -1 / B -1 [context, agree]
- `blocks.*.moe.down|lr|experts`: A 0 / B 0 [context, agree]
- `blocks.*.moe.down|eps|width`: A -1 / B -1 [context, agree]
- `blocks.*.moe.down|eps|depth`: A 0 / B 0 [context, agree]
- `blocks.*.moe.down|eps|experts`: A -1/2 / B -1 [DISPUTED]
- `blocks.*.moe.down|wd|width`: A 1 / B 1 [context, agree]
- `blocks.*.moe.down|wd|depth`: A 1 / B 1 [context, agree]
- `blocks.*.moe.down|wd|experts`: A 0 / B 0 [context, agree]

- Claim B: blocks.*.moe.router.weight, moe.up, moe.down eps along experts: declared the family -1 to 0 (-1/2 for a steady-state second-moment average); chose -1.
