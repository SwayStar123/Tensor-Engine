import json,collections,statistics
R='results/research/moment_calculus/'
rows=json.load(open(R+'scratch/rows4.json')); ar=json.load(open(R+'scratch/area4.json')); gen=json.load(open(R+'scratch/gen4.json'))
KN={'G1':'POLY-GAUSS','G2':'NONLIN-GAUSS','G3':'PAIR-GAUSS','G4':'STEIN','G5':'GAUSS-STRUCT','N1':'NUMERIC','D1':'DIST-FREE','P1':'POINTWISE','A1':'ASYMPTOTIC','R1':'RECURSION','S1':'META','X1':'OTHER'}
o=[]
EC=len(open('formal/TensorEngine/Proofs/ElementwiseClaims.lean').read().split('\n'))-1
LC=len(open('formal/TensorEngine/Proofs/LrTransferTwoStepCert.lean').read().split('\n'))-1
w=o.append
tot=collections.Counter(r['md'] for r in rows)
w("# Census 4: slice4.json (355 claims, 30 areas)\n")
w("Method: every claim's `lean` and `statement` was read and labelled by judgement (batches printed with `scratch/dump4.py`; labels in `scratch/cls_<Area>.txt`, assembled by `scratch/build4.py`; no keyword classifier). Proof spans MEASURED by `scratch/spans4.py`: regex for `theorem <name>_identity_holds` (and `_scaling_holds`) over every `formal/TensorEngine/**/*.lean` outside Generated/Axioms, span = theorem line to the line before the next top-level declaration (blank lines trimmed). Area proof lines MEASURED: `wc -l` of `Proofs/<proof_module>.lean` plus `Proofs/<proof_module>/**/*.lean` (proof module from `tensor_engine.claims.proof_module`; all 30 areas use the default library). Python lines MEASURED: `wc -l tensor_engine/claims/<module>.py`.\n")
w("Headline (MEASURED from census4.tsv): **355 claims: MOMENT_DECIDABLE YES %d, PART %d, NO %d.** YES+PART = %d (%.0f%%). The slice is dominated by width-limit theorems and program/meta claims (A1 %d + S1 %d + R1 %d = %d claims), none of which a moment calculus decides; the decidable mass sits in Elementwise, Composition, Dropout, RuleBundles, Norm, Updates, Recurrence and a few single claims.\n" % (tot['YES'],tot['PART'],tot['NO'],tot['YES']+tot['PART'],100*(tot['YES']+tot['PART'])/355, sum(r['kind']=='A1' for r in rows),sum(r['kind']=='S1' for r in rows),sum(r['kind']=='R1' for r in rows),sum(r['kind'] in('A1','S1','R1') for r in rows)))
w("Conventions I applied (judgement; they move counts, so stated):\n")
w("- HasDerivAt / adjoint-of-VJP claims have no moments and no taxonomy procedure for differentiation: NO, or PART when another conjunct is YES.\n- Per-entry algebra lifted to a mean over a symbolic `n` (e.g. `ms(x+y) <= 2(ms x + ms y)`, RMSNorm output identities) counts as POINTWISE-RCF YES; combinatorial reindex / scatter / concat / top-k statements are NO.\n- Pointwise bounds on tanh / sigmoid / silu / gelu / exp are NO (transcendental, not interval-decidable as a universal statement).\n- Jensen / MGF-hypothesis statements: PART with DISTFREE-SOS (a convexity schema, not polynomial SOS).\n- Statements about abstract functions (`F F' : R -> R` with Lipschitz hypotheses) or black-box executed ops (`Ops.orthogonalise`) are NO unless the moment part is explicit.\n- Rule-semantics bundles (`Rules.*Claims` over `Omega N`) are S1.\n- `witness` / `nonvacuous` claims (existence of a configuration meeting hypotheses) are S1.\n")
w("## 1. Table per KIND\n")
w("| KIND | name | claims | YES | PART | NO | PROCEDURE counts | identity-proof lines (sum / median) |\n|---|---|---|---|---|---|---|---|")
for k in KN:
    rs=[r for r in rows if r['kind']==k]
    if not rs:
        w(f"| {k} | {KN[k]} | 0 | 0 | 0 | 0 | - | - |"); continue
    md=collections.Counter(r['md'] for r in rs); pr=collections.Counter(r['proc'] for r in rs if r['proc']!='none')
    w(f"| {k} | {KN[k]} | {len(rs)} | {md['YES']} | {md['PART']} | {md['NO']} | {', '.join(f'{p} {c}' for p,c in pr.most_common()) or '-'} (none {sum(r['proc']=='none' for r in rs)}) | {sum(r['il'] for r in rs)} / {statistics.median(r['il'] for r in rs):g} |")
pr=collections.Counter(r['proc'] for r in rows)
w(f"| all | | 355 | {tot['YES']} | {tot['PART']} | {tot['NO']} | {', '.join(f'{p} {c}' for p,c in pr.most_common() if p!='none')} (none {pr['none']}) | {sum(r['il'] for r in rows)} / {statistics.median(r['il'] for r in rows):g} |")
sec=collections.Counter(s for r in rows for s in r['sec'].split(',') if s)
w(f"\nSecondary kinds attached (count of claims carrying each, MEASURED): {', '.join(f'{k} {v}' for k,v in sec.most_common())}.\n")
w("Reading the table: only %d claims have a Gaussian primary kind (G2 %d, G3 %d, G4 %d, G5 %d, G1 0), and of those %d are YES. Distribution-free second-moment algebra (D1: independence / orthogonality / symmetric law / Bernoulli masks) is the largest decidable class (%d YES + %d PART), then pointwise real algebra (P1: %d YES + %d PART). No claim in this slice is an Isserlis/Wick moment (G1 = 0; WICK appears once, as a dominating-polynomial step inside `act_gaussian_moments`).\n" % (sum(r['kind'] in('G1','G2','G3','G4','G5') for r in rows), sum(r['kind']=='G2' for r in rows),sum(r['kind']=='G3' for r in rows),sum(r['kind']=='G4' for r in rows),sum(r['kind']=='G5' for r in rows),sum(r['kind'] in('G1','G2','G3','G4','G5') and r['md']=='YES' for r in rows), sum(r['kind']=='D1' and r['md']=='YES' for r in rows),sum(r['kind']=='D1' and r['md']=='PART' for r in rows),sum(r['kind']=='P1' and r['md']=='YES' for r in rows),sum(r['kind']=='P1' and r['md']=='PART' for r in rows)))
w("## 2. Table per AREA\n")
w("`proof lines` = area proof module total (Proofs/<Area>.lean + Proofs/<Area>/**), shared helpers included; `identity lines` = sum of the claims' own `_identity_holds` spans. Many identity proofs are 2-line delegations into `Proofs/Programs/**` (103,556 lines, MEASURED `find Programs -name '*.lean' | xargs cat | wc -l`; all Proofs/ = 587,724), which no area total counts. Six Elementwise identity proofs live outside the area module, in `Proofs/ElementwiseClaims.lean` and one LrTransfer proof in `Proofs/LrTransferTwoStepCert.lean`; those two files are NOT in the area totals below (ElementwiseClaims.lean %s lines, LrTransferTwoStepCert.lean %s lines).\n" % (EC,LC))
w("| Area | claims | dominant kinds | Python lines | proof lines (area) | identity lines | YES | PART | YES+PART share |\n|---|---|---|---|---|---|---|---|---|")
by=collections.defaultdict(list)
for r in rows: by[r['area']].append(r)
for a in sorted(by,key=lambda a:-len(by[a])):
    rs=by[a]; kc=collections.Counter(r['kind'] for r in rs).most_common(3)
    y=sum(r['md']=='YES' for r in rs); p=sum(r['md']=='PART' for r in rs)
    w(f"| {a} | {len(rs)} | {', '.join(f'{k} {v}' for k,v in kc)} | {ar[a]['py_lines']} | {ar[a]['proof_lines']} | {sum(r['il'] for r in rs)} | {y} | {p} | {y+p}/{len(rs)} |")
w(f"| **total** | 355 | | {sum(ar[a]['py_lines'] for a in by)} | {sum(ar[a]['proof_lines'] for a in by)} | {sum(r['il'] for r in rows)} | {tot['YES']} | {tot['PART']} | {tot['YES']+tot['PART']}/355 |")
dec=[a for a in by if sum(r['md'] in('YES','PART') for r in by[a])*2>=len(by[a])]
w("\nAreas where at least half the claims are YES/PART (MEASURED from the table): %s; their combined area proof lines %d, Python lines %d. Areas with zero YES/PART: %s (proof lines %d). ESTIMATE: this is the proof mass a moment calculus could not touch.\n" % (', '.join(sorted(dec)), sum(ar[a]['proof_lines'] for a in dec), sum(ar[a]['py_lines'] for a in dec), ', '.join(sorted(a for a in by if not any(r['md']!='NO' for r in by[a]))), sum(ar[a]['proof_lines'] for a in by if not any(r['md']!='NO' for r in by[a]))))
yn=[r for r in rows if r['md']=='YES']; pt=[r for r in rows if r['md']=='PART']; no=[r for r in rows if r['md']=='NO']
w("Bespoke identity-proof lines by verdict (MEASURED, spans.json): YES %d claims / %d lines (median %g), PART %d / %d (median %g), NO %d / %d (median %g); `_scaling_holds` spans add %d (YES) / %d (PART) / %d (NO) lines. The YES claims' own spans are %.0f%% of all identity-proof lines in the slice; the shared helper lemmas they call are not attributed (per instructions).\n" % (len(yn),sum(r['il'] for r in yn),statistics.median(r['il'] for r in yn),len(pt),sum(r['il'] for r in pt),statistics.median(r['il'] for r in pt),len(no),sum(r['il'] for r in no),statistics.median(r['il'] for r in no),sum(r['sl'] for r in yn),sum(r['sl'] for r in pt),sum(r['sl'] for r in no),100*sum(r['il'] for r in yn)/sum(r['il'] for r in rows)))
w("## 3. TSV\n\n`results/research/moment_calculus/census4.tsv`: columns name, area, KIND, secondary, MOMENT_DECIDABLE, PROCEDURE, proof file:line span (identity theorem, paths relative to formal/TensorEngine/), reason (<=15 words), then identity_proof_lines, scaling_proof_span, scaling_proof_lines (extras). 355 data rows (verified with `awk`, see end).\n")
# top10
def block(n):
    f,ln=gen[n]; L=open(f).read().split('\n'); j=ln
    while j<len(L) and L[j].strip()!='': j+=1
    return f,ln,j,L[ln-1:j]
top=[('act_relu_forward','HALFLINE','E relu(z)^2 = v/2 is the half-line second moment; homogeneity is pointwise.'),
('act_leaky_relu_forward','HALFLINE','Same half-line table with slope s symbolic: v(1/2 + s^2/2); sandwich bound pointwise RCF.'),
('shift_gaussian_moments','HALFLINE','E u^2 and E|u|^3 of N(0, tau^2): absolute-moment table, closed form with sqrt(2/pi).'),
('gaussian_row_abs_sum','HALFLINE','E|N(0, s^2 ||c||^2)| per row times n rows; linear Gaussian combination reduces to one half-line moment.'),
('sign_product_arcsine','PAIRKERNEL','Orthant/arcsine pair kernel: E[sign Z1 sign Y] = (2/pi) arcsin rho and the orthant probability.'),
('mul_forward','DISTFREE-SOS','Independent factorisation E[(XY)^2] = E X^2 E Y^2; pure independence rewriting.'),
('residual_forward','DISTFREE-SOS','Variance of an orthogonal sum over L (symbolic) blocks: cross terms vanish by hypothesis.'),
('mlp_init_forward','DISTFREE-SOS','relu(z)^2 + relu(-z)^2 = z^2 with symmetric laws, then orthogonal-weight second moment, twice; no Gaussianity.'),
('dropout_forward','DISTFREE-SOS','Bernoulli mask with P(m=1)=q independent of x: unbiasedness and E y^2 = E x^2 / q.'),
('rms_norm_output','POINTWISE-RCF','Deterministic: ms(out) = g^2 ms/(ms+eps) <= g^2; real algebra with sqrt cleared.')]
w("## 4. Ten representative YES claims\n\nLean statements are quoted from `Generated/<Area>.lean` at the `def <name>_identity` line (QUOTED, first lines only when long); constants appear inlined there (e.g. `1/2`), the `{k_...}` placeholders in claims.json are the engine constants.\n")
for i,(n,p,why) in enumerate(top,1):
    f,ln,j,b=block(n)
    r=[x for x in rows if x['name']==n][0]
    w(f"**{i}. `{n}`** ({r['area']}, {r['kind']}, procedure {p}; bespoke proof {r['span']}, {r['il']} lines). QUOTED `{f}:{ln}`:\n```lean\n"+'\n'.join(b[:8])+("\n  ..." if len(b)>8 else "")+f"\n```\nDecided by {p}: {why}\n")
nos=[('post_filter_muon_descent_mean','Gaussian expectation of <G, orth(G)> for an iid N(0,v) matrix, bounded below by 17/25 E[|G|_F^2/(|G|_F+eps)]. Neither side has a closed form; the inequality is a pointwise fact about Newton-Schulz (`Capture.orthogonalise_descent`) and the Gaussian law only supplies integrability and positivity. A moment table has no row for a black-box matrix function.'),
('shift_sgd_expectation','Product-Gaussian Taylor lower bound for an ABSTRACT F with Lipschitz bounded F\'. The integrand uses F itself on shifted arguments; with F universally quantified there is no explicit function to integrate, so no Gaussian-shift/Stein rewriting terminates in a closed form (the three sibling claims `shift_adam_expectation`, `shift_monotone_*` are the same shape).'),
('gaussian_fixed_delta_pairing','Looks like a Stein/Gaussian moment: n^2 max(0, sqrt(2/pi) s - eps/||c||)^2 <= E sum_k (sum_r S_r/(|S_r|+eps) s Z_rk)^2 with S_r Gaussian. The eps-damped sign has no closed-form orthant/Stein value; the bound needs Stein, a lower bound on E[1/(|S|+eps)^2]-type terms, then Jensen (mean-square >= square-of-mean) on the sum over rows. At eps = 0 (`gaussian_fixed_delta_pairing_zero`) it drops to PART/STEIN.'),
('adam_sde_limit_classes','Gradients f + s xi_j with iid N(0,1) xi; mean/variance of the SUM of K Adam updates with explicit constants K1,K2,K3 uniform in K and in every beta2 >= bmin. Adam\'s update is a ratio of two exponential moving averages of the same Gaussian stream (negative moments of an EMA, `adam_sde_ema_neg_moment`); the statement is a bound uniform over a growing axis (compute-vs-prove U), not a value at one point, and the ratio law has no table entry.'),
('nexort_ket_law','The kets of a Gaussian NE x OR program are, by Def 2.6.5, jointly Gaussian "hat" variables with prescribed covariance plus register kets that are nonlinear functions of them. The statement is the existence of a CONTINUOUS LINEAR zHat with the pushforward of stdPi K equal to the ket law for an arbitrary primitive program P: a structural fact about an inductively defined program syntax (G5), not an evaluation of any expectation.')]
w("## 4b. Five hard NO cases in Gaussian-looking territory\n")
for i,(n,why) in enumerate(nos,1):
    f,ln,j,b=block(n); r=[x for x in rows if x['name']==n][0]
    w(f"**{i}. `{n}`** ({r['area']}, {r['kind']}, {r['md']}; bespoke proof {r['span']}, {r['il']} lines). QUOTED `{f}:{ln}`:\n```lean\n"+'\n'.join(b[:7])+("\n  ..." if len(b)>7 else "")+f"\n```\nWhy NO: {why}\n")
w("Other near-misses (also in census4.tsv): `act_gaussian_moments` (PART: bounds E tanh(z)^2 <= min(v,1) by pointwise domination, sigmoid identity not closed form), `tanh_*lr_transfer*` (PART/QUAD: certified at points, claimed on intervals and every horizon), `sp_tanh_no_uniform_transfer` (NO: argmin selector convergence).\n")
w("## 5. Recurring patterns and families\n")
def fam(pred): 
    rs=[r for r in rows if pred(r)]; return rs
def fl(rs): return f"{len(rs)} members, identity lines {sum(r['il'] for r in rs)} (per member: "+', '.join(f"{r['name']} {r['il']}" for r in rs)+")"
w("All counts below MEASURED from `rows4.json` (names / `lean` text); the grouping is mine.\n")
f1=fam(lambda r:r['name'].endswith('network_law') or r['name'].endswith('network_law_fresh') or r['name'].endswith('network_law_one_step'))
w(f"1. **`*_network_law` re-statements** (22 of the 23 NetLaw claims): the same sentence 'conclusions of `X_limit` under the iid NETWORK law `netLawD`' applied to each executed-limit theorem (SGD, Adam, norm, batch, Muon, relu, attention). {fl(f1)}. All A1 NO except one R1 invariance claim; proofs are 3-10 line transfers from the matsLaw version.\n")
f2=fam(lambda r:r['area']=='Outer')
w(f"2. **Outer / TP4b program theorems**: {len(f2)} claims, {sum(r['il']==2 for r in f2)} of them with an identity proof of exactly 2 lines (one `fun` / `exact` delegating into `Proofs/Programs/Outer*`), total {sum(r['il'] for r in f2)} lines for the area's claims vs {ar['Outer']['proof_lines']} area lines. Sub-grid: {{gaussian, nongaussian}} x {{in-probability, complete, a.s.}} x {{scalar, vector}} x {{PL, Wasserstein, rate, partials}} (e.g. `nongaussian_empirical_{{probability,complete,ae}}`, `gaussian_empirical_{{probability,complete,ae}}`, `nexort_{{scalar,vector}}_rate{{,_as}}`, `nexort_{{scalar,vector}}_partials{{,_random}}`). All A1/G5/X1, NO.\n")
f3=fam(lambda r:'HasDerivAt' in r['lean'])
w(f"3. **HasDerivAt adjoint / gradient claims**: {len(f3)} claims whose `lean` contains `HasDerivAt` ({sum(r['md']=='NO' for r in f3)} NO, {sum(r['md']=='PART' for r in f3)} PART), identity lines {sum(r['il'] for r in f3)}. Core family: `*_backward_adjoint` / `*_backward` for add, mul, gain, lerp, residual, broadcast, RMS/Layer/L2 norm (rms 23, layer 13, l2 21 lines), nGPT residual (19), `delta_rule_backward_{{query 12, value 14, key 51, beta 24, decay 46}}`, `adam_batch_gradient` 5, `batch_mlp_gradient` 4, `attention_backward_is_gradient` 3. They all assert 'the executed backward is the derivative of the executed forward'; none touches a moment.\n")
f4=fam(lambda r:r['name'].startswith('act_exp'))
w(f"4. **`act_exp_*`** (Elementwise): {fl(f4)}. Three variants x {{forward, change, backward}} over {{bounded |x|<=R, sub-Gaussian MGF, nonpositive}}: pointwise exp bounds (NO), MGF/Jensen (PART or NO).\n")
f5=fam(lambda r:r['kind']=='D1' and r['md']=='YES')
w(f"5. **Second moment of an orthogonal / independent sum** (the D1-YES core): {len(f5)} claims, identity lines {sum(r['il'] for r in f5)}: {', '.join(f'{r['name']} {r['il']}' for r in f5)}. The same fact, E(sum a_i)^2 = sum E a_i^2 under pairwise orthogonality, is re-proved with slightly different wrappers in `add_forward` 21, `broadcast_backward_sum` 8, `gain_param_gradient` 9, `residual_forward` 17, `delta_rule_readout_moment` 5, `shortconv_window` 35, `independent_update_action` 41, `dropout_noise*` 28/49, `residual_depth_sums` 5 and again inside `residual_stream_filtration` 190, `residual_mlp_stream`, `residual_attention_stream`, `deep_mlp_init`. A DISTFREE-SOS checker over (orthogonality hypotheses) decides all of them.\n")
f6=fam(lambda r:r['name'].startswith('batch_relu') )
w(f"6. **relu-kink / freshness variants**: `batch_relu_*` {fl(f6)}; plus `adam_batch_relu_*`, `adam_relu_*`, `norm_mlp_adam_relu_*`: 31 claims in total contain `relu` in the five program-limit areas (identity lines 136). Each variant swaps the discharge of the no-atom hypothesis `KinksOK` (full, `_fresh`, `_one_step`) and re-states the same limit; per-member proofs are 2-10 lines.\n")
f7=fam(lambda r:r['kind']=='S1')
w(f"7. **Witness / non-vacuity claims** (S1): {len(f7)} claims, identity lines {sum(r['il'] for r in f7)} (median {statistics.median(r['il'] for r in f7):g}); areas: {', '.join(f'{a} {c}' for a,c in collections.Counter(r['area'] for r in f7).most_common())}. Existence of a config satisfying a hypothesis bundle (`*_nonvacuous*`, `*_witness`, `*_hypotheses_satisfiable`).\n")
f8=fam(lambda r:'prenorm_' in r['name'])
w(f"8. **`prenorm_*_trained_*` grid** (TrainedStack + TrainedDeep): {fl(f8)}. Grid axes: optimizer {{Adam, Muon, gain-Adam, gain-Muon, AdamW transformer}} x alpha {{1, 1/2, 1/2 sym, 1/2 gauss}} x {{theorem, nonvacuous witness}}; same `trained_rules` semantic header repeated in every statement.\n")
f9=fam(lambda r:'pivot' in r['name'])
w(f"9. **AdamBatch pivot claims** (X1): {fl(f9)}; `adam_batch_cancel_pivot_zero` (43 lines) is a six-part bundle; the others state nonzero Cholesky pivots under different input-geometry hypotheses (diagonal, Gram-nonsingular, ridge-separated, sign-distinct, generic).\n")
f10=fam(lambda r:r['name'].startswith('vardim_initial') or r['name'] in('vardim_ratio_modes','vardim_ratio_modes_as','vardim_box_modes'))
w(f"10. **VarDim modes / initial-scalar rates**: {fl(f10)}; the statements differ in (rate / a.s. / in probability / modes) quantifiers over one fixed variable-dimension program class.\n")
f11=fam(lambda r:r['area']=='Dropout')
w(f"11. **Dropout** (decidable block): {fl(f11)}; all D1 YES (Bernoulli-mask factorisation, pairwise-independent masks).\n")
w("12. **Delta-rule** (`delta_rule_*`, Recurrence): 15 claims, 5 `_backward_*` HasDerivAt claims of 12-51 lines each (147 lines together), 2 D1-YES moment claims (`delta_rule_readout_moment` 5, `shortconv_window` 35), the rest recurrence algebra (R1/P1, NO).\n")
w("\n## 6. Observations (CONJECTURE unless a count is quoted)\n")
w("- CONJECTURE: a moment calculus replaces at most the %d YES claims and the decidable conjunct of %d PART claims; its payoff in this slice is bounded by the YES/PART identity-proof lines (%d of %d, MEASURED), not by the area totals, because 2-line delegations hide the real cost in `Proofs/Programs/**`.\n" % (tot['YES'],tot['PART'],sum(r['il'] for r in yn+pt),sum(r['il'] for r in rows)))
w("- The decidable classes in this slice are mostly NOT Gaussian: DISTFREE-SOS (independence / orthogonality / symmetric-law / Bernoulli) has %d claims vs HALFLINE 5, PAIRKERNEL 2, STEIN 3, WICK 1, QUAD 6. A distribution-free second-moment schema is the higher-leverage first procedure for this slice.\n" % pr['DISTFREE-SOS'])
w("- Gaussian-looking claims that are NO are those whose expectation is of a black-box or abstract function (`Ops.orthogonalise`, abstract `F'`) or a ratio-type update (damped sign, Adam EMA ratio), or whose content is uniform over a growing axis (compute_not_prove (U)).\n")
open(R+'census4.md','w').write('\n'.join(o)+'\n')
