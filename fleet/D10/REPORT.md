F200-D10 | DONE | 3 axis-metamorphic mismatch families (joint table vs the ray's own derivation) on 11 finished graphs; rename, reorder and the Llama replica are clean; HDiT unfinished

# F200-D10: metamorphic hunt across scaling axes

Master bbf02df, verified core built (`tools/build_core.py`), ADAM only. Harness: `fleet/D10/metamorph.py <model>`
(read-only; raw output in `results/`). Relations, on rendered coefficients (`parameterize`), each read as the exponent
on a ray (`Mono.at` / `Envelope.at`):

| relation | meaning |
|---|---|
| repeat | the same graph twice gives the same table |
| rename | axes renamed (sort order reversed; names cycled, so "width" names the depth axis) gives the renamed table |
| identity / restrict | joint table at one axis == table of `g.along({a: 1}, a)` |
| compose | joint table on `a^i b^j`, (i, j) in (1,1), (1,2), (2,1) == table of `g.along(ray)` |
| training | batch / duration factors (`TrainingScale.noise_dominated`) sit on top and restrict alike |

The ray side is derived with the joint's resolved assumptions (`solve._along_assumptions`), as
`tests/ray_restriction_audit.py` does; `Derivation.ray_refusal` is honoured (none fired).

## Results

| model (axes) | result |
|---|---|
| mlp (width) | clean |
| lookup_mlp, vocab / ctx on own axes (width, vocab, ctx) | clean |
| transformer(ff_axis) (width, ffn) | clean |
| deep_transformer (width, depth) | clean |
| prenorm_mlp_stack (width, depth) | clean |
| multi_stream (width) | clean |
| zoo Llama traced at widths 32/64, depths 1/2 (width, depth) | clean, training relations included |
| mlp_with_positions (width, positions) | **M1** |
| topk_moe, experts on its own axis (width, experts) | **M2** |
| topk_moe growing top-k (width, experts) | **M2** (ln eps) |
| deep_transformer(modern, kv_groups, positions) (width, depth, positions) | **M3** |
| hdit_graph (width, depth_outer, depth_mid) | not finished in the time box (3 axes, ~26 s a derive); no result |

Rename / reorder, repeat and training-on-top: no mismatch on any finished model. No literal axis name decides a
coefficient on these graphs. 3 mismatches found (the stop was 10).

## M1. A joint init keeps no positions branch (`repros/m1_positions_diagonal.py`)

`mlp_with_positions`, joint: `W_out` init `n^-1`, while its lr and mu are `min(P^1/2 n^-1, n^-1/2)`; eps of `W_in`,
`W_h` are `n^-1`. On `positions = width` the joint reads -1 for all three; the ray's derivation gives -1/2 under the
joint's resolved assumptions and -3/4 under fresh default assumptions (three answers for one ray). Width-only and
positions-only agree. The repo's own audit, which does not list this graph (`tests/test_ray_restriction.py:10`), fires
on it: "W_out's init and update move apart", "forward[W_out] moves by -1/4".

- Where: the init exponents are solved as one monomial per parameter while the update they are sized against is an
  envelope; eps then follows the init-scale gradient (`tensor_engine/solve.py:4199`, `mono_min` over readings that
  include the init reading at 4126).
- General fix: an init bounded by an envelope-valued change is itself the envelope (solved per face of the envelope,
  as lr already is), or the derivation states a ray limit for it; never a monomial extrapolated from the axes. Add the
  graph to the audit's cases. The fresh-vs-resolved assumption gap on the ray (-3/4 vs -1/2) needs its own
  explanation.

## M2. The joint table is wrong on a face of the cone (`repros/m2_moe_experts_face.py`)

`topk_moe` with experts on its own axis: joint `grad(embed) = min(experts^1/2 n^-1, n^-1/2)`. Along experts alone the
joint reads 0, `Derivation.exponent_at("grad", "embed", {"experts": 1})` returns 0 with no refusal, and eps (embed, ln)
reads 0; the experts-only derivation gives `experts^1/2` for the gradient and both eps. Interior rays agree, even
`experts^100 width^1`: the value jumps at the face width = fixed. With growing top-k the same face gives ln eps
-1/2 (joint) against 0. The audit misses it: sigma, mu and multipliers agree, only the gradient (hence eps) differs,
so its docstring's "rendered coefficients follow from these" does not hold for eps.

- Where: `tensor_engine/solve.py:654` (`ray_refusal`) and `:666` (`exponent_at`): `face_readings` is None, so a face
  is read by extrapolating the interior envelope.
- General fix: a ray with an axis held is admitted only where every order the derivation decided strictly in the
  interior still holds there; otherwise the face gets its own reading (the existing `FaceReadings`) or a refusal.
  Extend the audit to single-axis rays and to the gradients eps is sized at.

## M3. The joint table reads a ray whose own derivation does not settle (`repros/m3_deep_positions_width.py`)

`deep_transformer(modern=True, kv_groups=True, positions=Mono.of(positions=1))`: the joint derivation has no issue,
`ray_refusal` is None on `positions^i width^j` (all three ratios, depth held) and every rule has an exponent there. The
derivation on the ray is unsettled: "residual stream gradients diverge: s[stream] = s[stream] t^(1/2) has no finite
least solution" (`tensor_engine/fixpoint.py:344`). Each axis alone agrees. Which side is right is not decided here:
either the joint is unsound on these rays or the ray's fixed point refuses a settled case.

- Where: `tensor_engine/solve.py:6462` (`_state_ray_limits`) records no limit for the rays on which the stream's
  fixed-point factor exceeds 1.
- General fix: the joint fixed point's convergence is decided on every ray of the cone (the factor as a scale, not
  per axis); rays where it fails become `ray_limits`, so `ray_refusal` and the rules' `ray_limits` say so.

## Limits

ADAM only; SGD and MUON not run. HDiT unfinished. The dig did not establish which side of M2 and M3 is correct, only
that the two disagree without a stated refusal. `on_axes` in the harness moves zoo dims onto their own axes by
wrapping `Graph.dim` during the build (the zoo puts most dims on "width").
