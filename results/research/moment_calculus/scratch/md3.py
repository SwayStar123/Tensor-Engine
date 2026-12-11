import json,collections,re,glob,statistics as st
R='results/research/moment_calculus/'
rows=json.load(open(R+'scratch/rows3.json')); ar=json.load(open(R+'scratch/areas3.json'))
d={x['name']:x for x in json.load(open(R+'slice3.json'))}
out=[]
w=out.append
N=len(rows)
w(f"# Census 3 (slice3.json, {N} claims)\n")
w("Method: every claim's `lean` and `statement` read and classified by judgement (batches printed with scratch/show3.py, labels in scratch/census3_labels.txt; no keyword classifier). Proof spans measured by scratch/proofs3.py (index of every `theorem`/`lemma` under formal/TensorEngine, span = theorem line to next top-level declaration, theorem names from `Claim.theorems()` = identity, scaling, facts). Area proof lines: `wc -l` of Proofs/<proof_module>.lean plus Proofs/<proof_module>/**/*.lean (scratch/areas3.json). Python lines: `wc -l` of the claim module. All numbers MEASURED unless marked ESTIMATE.\n")
w("Conventions used (my judgement, not in TAXONOMY): MOMENT_DECIDABLE is YES/PART only where there is a moment/expectation/law content; pure pointwise or finite-sum claims (P1) are NO (not moment statements) and carry PROCEDURE POINTWISE-RCF only when pointwise real algebra with finitely many scalars would decide them. A claim is YES only if all conjuncts are covered by listed procedures (a `+` is not used; the main one is named). Symbolic exponents in L^p norms, symbolic depth/width recurrences, tails of operator norms, limits and program semantics are NO. One procedure outside the fixed list was needed: GAUSSLAW (pushforward of Gaussian law by a linear map / orthogonal projection / conditioning), used for 1 claim (G5 structural facts).\n")
# Part 1
kinds=['G1','G2','G3','G4','G5','N1','D1','P1','A1','R1','S1','X1']
w("## 1. Counts by KIND\n")
w("| KIND | count | YES | PART | NO | PROCEDURE counts |\n|---|---|---|---|---|---|")
for k in kinds:
    rs=[r for r in rows if r['kind']==k]
    if not rs: continue
    c=collections.Counter(r['md'] for r in rs); pc=collections.Counter(r['proc'] for r in rs)
    w(f"| {k} | {len(rs)} | {c['YES']} | {c['PART']} | {c['NO']} | "+', '.join(f"{p}:{n}" for p,n in sorted(pc.items(),key=lambda t:-t[1]))+" |")
c=collections.Counter(r['md'] for r in rows)
w(f"| total | {N} | {c['YES']} | {c['PART']} | {c['NO']} | "+', '.join(f"{p}:{n}" for p,n in sorted(collections.Counter(r['proc'] for r in rows).items(),key=lambda t:-t[1]))+" |\n")
w("Taxonomy codes: G1 POLY-GAUSS, G2 NONLIN-GAUSS, G3 PAIR-GAUSS, G4 STEIN, G5 GAUSS-STRUCT, N1 NUMERIC, D1 DIST-FREE, P1 POINTWISE, A1 ASYMPTOTIC, R1 RECURSION, S1 META, X1 OTHER (here X1 = abc/abcd exponent-space classification: linear arithmetic and polyhedral geometry of parametrisation exponents, TP4Class/TP4bDich).\n")
w(f"Headline: {c['YES']} YES + {c['PART']} PART of {N} ({100*(c['YES']+c['PART'])/N:.1f}%); {sum(1 for r in rows if r['kind'] in ('A1','S1','X1','R1','P1'))} claims ({100*sum(1 for r in rows if r['kind'] in ('A1','S1','X1','R1','P1'))/N:.0f}%) are limits, program semantics, exponent geometry, recurrences or deterministic algebra, outside any moment calculus.\n")
# Part 2
w("## 2. Per-area table\n")
w("proof lines = area total (Proofs/<module>.lean + subdirectory, includes shared helpers); identity span = sum of bespoke theorem spans of the area's claims (all parts: identity/scaling/facts).\n")
import os
def hostlines(rs):
    fs={sp.split(':')[0] for r in rs for sp in r['spans'].split(';')}
    return len(fs),sum(len(open('formal/TensorEngine/'+f,encoding='utf8').read().split('\n')) for f in fs)
w("hosting = distinct files that contain the area's claim theorems (count, total lines); differs from the proof-module total when proofs live in other-named files (e.g. TP4bDich, AdamLimit).\n")
w("| area | claims | dominant kinds | Python lines | proof lines (area module) | hosting files (lines) | bespoke span lines (sum) | YES | PART | YES+PART |\n|---|---|---|---|---|---|---|---|---|---|")
byarea=collections.defaultdict(list)
for r in rows: byarea[r['area']].append(r)
tot_py=tot_pr=0
for a,rs in sorted(byarea.items(),key=lambda t:-len(t[1])):
    kc=collections.Counter(r['kind'] for r in rs).most_common(3)
    kd=', '.join(f"{k}:{n}" for k,n in kc)
    c=collections.Counter(r['md'] for r in rs)
    w(f"| {a} | {len(rs)} | {kd} | {ar[a]['py_lines']} | {ar[a]['proof_lines']} ({ar[a]['proof_files']} files) | {hostlines(rs)[0]} ({hostlines(rs)[1]}) | {sum(r['tot'] for r in rs)} | {c['YES']} | {c['PART']} | {c['YES']+c['PART']} |")
    tot_py+=ar[a]['py_lines']; tot_pr+=ar[a]['proof_lines']
w(f"| total (30 areas) | {N} | | {tot_py} | {tot_pr} | | {sum(r['tot'] for r in rows)} | {c0 if False else sum(1 for r in rows if r['md']=='YES')} | {sum(1 for r in rows if r['md']=='PART')} | {sum(1 for r in rows if r['md']!='NO')} |\n")
ymp=[a for a in byarea if any(r['md']!='NO' for r in byarea[a])]
y_py=sum(ar[a]['py_lines'] for a in ymp); y_pr=sum(ar[a]['proof_lines'] for a in ymp)
w(f"Areas containing at least one YES/PART claim: {len(ymp)} ({', '.join(sorted(ymp))}); their Python lines {y_py}, area proof lines {y_pr}. ")
w("CAVEAT (measured): area proof totals are dominated by areas whose claims are NO (Blocks 32193, Solver 33845, TP4Class 22783, DepthRay 13939 lines); only a small part of the YES/PART areas' proof lines is the moment algebra itself, and bespoke spans are tiny because identity theorems delegate to shared lemmas (e.g. `linear_init_forward_identity_holds` is a 4-line wrapper over `linear_init_forward_pairwise`, Proofs/Linear.lean:52-56). So bespoke span lines UNDERSTATE the true per-claim cost; area totals OVERSTATE it. Truth for the YES set is between (ESTIMATE, not measured).\n")
yes=[r for r in rows if r['md']=='YES']; part=[r for r in rows if r['md']=='PART']
ys=sum(r['tot'] for r in yes); ps=sum(r['tot'] for r in part)
w(f"Bespoke spans of the YES claims: total {ys} lines, median {st.median([r['tot'] for r in yes])}; PART: total {ps}, median {st.median([r['tot'] for r in part])}; all claims: total {sum(r['tot'] for r in rows)}, median {st.median([r['tot'] for r in rows])} (measured, scratch/rows3.json).\n")
# Part 4
def genline(area,name):
    f=f"formal/TensorEngine/Generated/{area}.lean"
    try: L=open(f,encoding='utf8').read().split('\n')
    except: return None,None,None
    for i,l in enumerate(L):
        if l.startswith(f"def {name}_identity :") or l.startswith(f"def {name}_identity ") :
            j=i+1
            while j<len(L) and L[j].strip()!='' : j+=1
            return f,i+1,L[i:j]
    return f,None,None
w("## 3. TSV\n")
w("results/research/moment_calculus/census3.tsv (columns: name, area, KIND, secondary, MOMENT_DECIDABLE, PROCEDURE, proof file:line spans of identity then other theorem parts, summed span lines, reason). Spans are paths under formal/TensorEngine/.\n")
w("## 4. Ten representative YES claims\n")
pick=[('linear_init_forward','DISTFREE-SOS: expand the square, kill cross terms by the stated orthogonality, factor by independence'),
('contract_self_diagonal','DISTFREE-SOS: coherent mean, fourth-moment variance, Cauchy-Schwarz; hypotheses are explicit moments'),
('batch_gradient_iid','DISTFREE-SOS: second moment of a sum of pairwise-independent terms'),
('positions_stein','STEIN: E[X s(G)] = (<a,b>/|a|^2) E[G s(G)] for jointly Gaussian linear functionals, then sign case'),
('positions_sign_action','PAIRKERNEL (arcsine/orthant for E[x sign G]) with STEIN for cross terms and independence across coordinates'),
('positions_linear_step','WICK: moments of products of linear Gaussian functionals (G/eps)'),
('act_abs_mean','HALFLINE: pointwise pair identity |act(z)|+|act(-z)|=|z| plus symmetry plus closed-form E|z| (half-line moment)'),
('act_hardswish_lower','POINTWISE-RCF on the symmetrised pair (hardswish(z)^2+hardswish(-z)^2 lies in [z^2/2, z^2], piecewise polynomial in z) then integrate against any symmetric law'),
('act_gaussian_brackets','QUAD: certified rational bracketing of E phi(z)^2, E phi\'(z)^2 over a variance box (the claim is the checker soundness statement)'),
('lora_gaussian_projection_law','GAUSSLAW (outside the fixed list): pushforward of an iid Gaussian matrix by x -> A x is a product Gaussian of variance v|x|^2')]
for n,pr in pick:
    r=[q for q in rows if q['name']==n][0]
    f,ln,txt=genline(r['area'],n)
    w(f"**{n}** ({r['area']}, {r['kind']}, {r['md']}). Procedure: {pr}. QUOTED {f}:{ln}")
    if txt:
        t=txt[:14]
        w("```lean\n"+'\n'.join(t)+("\n  ..." if len(txt)>14 else "")+"\n```")
    w('')
w("## 4b. Five hard NO cases in Gaussian-looking territory\n")
hard=[('adam_sde_scaled_susceptibility_bounds',"E[xi_k^2/(sqrt(sum_l c_l xi_l^2)+e)] for iid N(0,1) with symbolic n, weights a,c (sum c = 1): the integrand is a ratio with a square root of a random quadratic form; the claim is two-sided bounds uniform in n and c, proved by Jensen/concentration. No closed form, symbolic dimension rules out quadrature (CONJECTURE: Laplace/Fourier tier could handle fixed n only)."),
('block_depth_two_correlation',"Exact E[corr^2] = ms(u) ms(v)(1+c^2)^(L-1)/n at iid Gaussian blocks: Wick-computable for each fixed L, but the claim is for symbolic depth L (a recursion over the growing axis, compute_not_prove's U); needs an induction/transfer-matrix rule, not a moment evaluation."),
('trained_attention_gaussian_event',"Probability that Gaussian init satisfies operator-norm and chi-square events with explicit (81 e^-8)^n tails: tail/net arguments (epsilon-nets, Chernoff), not moments of fixed polynomials; symbolic n."),
('block_zdot_stein',"Stein form of the zdot coefficient of the embedded limit program: the left side is the engine's limit-program object (Programs.GenX.pg of thetaStarG) so deciding the equality requires the limit calculus; the right side is a Gaussian integral that Stein would handle."),
('act_kernel_pos',"Positivity of q_{l+1} = sigma^2 E phi(sqrt(q_l) Z)^2 for ALL layers l and all continuous polynomially-bounded phi that is nonzero somewhere: each step is a Gaussian expectation, but the claim quantifies over phi and over l (induction), so no fixed-parameter evaluation decides it.")]
for n,wy in hard:
    r=[q for q in rows if q['name']==n][0]; f,ln,_=genline(r['area'],n)
    w(f"- **{n}** ({r['area']}, {r['kind']}; QUOTED {f}:{ln}): {wy}")
w('')
# Part 5 families
w("## 5. Recurring families\n")
fam=[
("Second moment of a linear form with pairwise-orthogonal / uncorrelated (mean+noise) terms, E[(sum c_i u_i)^2] = ...",
 ['linear_init_forward','linear_backward_random','grouped_member_sum','attend_mean_plus_noise','contract_backward_keys','contract_backward_queries','attend_backward_values','attend_backward_probs','weighted_sum_orthogonal','coefficient_gradient','trained_attention_glin','batch_gradient_iid','prefix_l2'],
 "all YES/DISTFREE-SOS; near-verbatim hypothesis list (MemLp 2, pairwise orthogonal, mean zero, second moment s^2)"),
("Symmetric-law pointwise bracket E phi(z)^2 in [lo*m, hi*m] per activation",
 ['act_silu_lower','act_gelu_lower','act_gelu_tanh_lower','act_hardswish_lower'],
 "identical statement up to the activation; only hardswish is YES (piecewise polynomial), the rest PART (transcendental pointwise bracket)"),
("Independent-gradient factorisation E[(G phi'(X))^2] = E G^2 E phi'^2 plus Gaussian bounds",
 ['act_backward_lower','act_gelu_backward_lower','act_bounded_decay_backward_lower'],
 "PART/DISTFREE-SOS"),
("Gaussian E phi(z)^2 bounds uniform in variance",
 ['act_tanh_lower','act_relu6_lower','act_sin_lower','act_gaussian_brackets'],
 "PART/QUAD; act_gaussian_brackets is the checker that discharges the others' interval cases"),
("Leaky-ReLU / softmax / deterministic pointwise bounds (P1 with meanSquare or finite sums)",
 ['act_leaky_relu_backward_lower','act_leaky_relu_change_lower','softmax_uniform_init','softmax_derivative','softmax_repeated_key_spread','softmax_derivative_noncancellation','softmax_score_comparison','softmax_concentration','depthmix_uniform_weights','depthmix_spread_weights'],
 "P1, NO"),
("Pairing claims per optimizer (first-step pairing <G,U> >= 0)",
 ['first_step_descent','sgd_pairing','sign_pairing','adam_first_step_pairing','orthogonal_pairing','kronecker_pairing','rotated_pairing','grafted_pairing','sphere_step_pairing'],
 "P1/R1, NO; one per optimizer descriptor"),
("Calculus: scale-invariance / damping homogeneity per optimizer",
 ['adam_damping','orthogonal_damping','kronecker_damping','graft_norm','sgd_momentum','sign_step'],
 "P1/R1, NO"),
("Residual vs pre-norm limit pairs (same statement, pre-norm adds eps, gamma)",
 ['residual_init_limit','prenorm_init_limit','residual_init_depth','prenorm_init_depth','residual_t_steps_executed','prenorm_t_steps_executed','residual_sgd_gradients','prenorm_sgd_gradients','residual_t_steps_limit','prenorm_t_steps_limit','residual_step_depth_uniform','prenorm_step_depth_uniform','residual_step_alpha1_uniform','prenorm_step_alpha1_uniform'],
 "A1/S1/P1, NO; 7 of 14 are copies of the other 7 with the pre-norm stream"),
("Norm/Adam/Residual/PreNorm MLP quadruple: executed / gradient_is_derivative / t_steps_limit / tanh_logistic",
 ['adam_mlp_t_steps_executed','norm_mlp_t_steps_executed','residual_t_steps_executed','prenorm_t_steps_executed','norm_mlp_gradient_is_derivative','residual_sgd_gradients','prenorm_sgd_gradients','adam_mlp_t_steps_limit','norm_mlp_t_steps_limit','residual_t_steps_limit','prenorm_t_steps_limit'],
 "same three-part template (exact executed = program semantics at every width; HasDerivAt gradients; Tendsto limit) instantiated per architecture; all NO"),
("NETSOR master theorem variants (in probability, a.s., complete, vectors, all degrees)",
 ['netsor_moment_master_moments','netsor_moment_master_joint_pl','netsor_moment_stable_all_degrees','master_initial_in_probability','master_initial_ae','master_initial_vectors_ae','master_initial_complete','block_master_theorem','block_moments','block_master_free','block_master_piecewise'],
 "A1, NO"),
("Block attention/MoE limit witnesses (same Tendsto template, different Spec)",
 ['block_attention_heads','block_attention_witness','block_mqa_conditional_limit','block_gqa_witness','block_gqa_groups','block_mqa_key_groups','block_random_stream','block_random_stream_general','block_random_out','block_moe_experts','block_moe_group_softmax','block_moe_normalised_gate','block_moe_topk','block_moe_topk_witness','block_moe_expert_witness'],
 "A1, NO; 15 claims, one template: Tendsto of the averaged statistic to blockLimit"),
("TP4 abc polyhedron/facet claims (exponent geometry)",
 [r['name'] for r in rows if r['kind']=='X1' and r['area']=='TP4Class'],
 "X1, NO; linear arithmetic in exponent space, not moments"),
("TP4 stability/feature-learning iff statements (same hypotheses `Pseudostable`, `paperActivations`, one conclusion each)",
 [r['name'] for r in rows if r['kind']=='A1' and r['area']=='TP4Class'],
 "A1, NO; each is a one-line iff on top of a shared master theorem"),
("TP4b exponent-test dichotomy iff statements and clipped / NT limit family",
 [r['name'] for r in rows if r['kind']=='A1' and r['area']=='TP4bDich'],
 "A1, NO"),
("Solver certificate soundness (checker true -> semantic fact)",
 ['lp_certificate','envelope_certificate','uniqueness_certificate','fixed_point_certificate'],
 "S1, NO; already the verified-core pattern"),
("AdEMAMix variants of Adam SDE bounds (same hypotheses b1,b2,b3,alpha,bmin,e, iid N(0,1))",
 ['adam_sde_mixture_linear_response','adam_sde_mixture_efree','adam_sde_mixture_covariance_efree','adam_sde_scaled_linear_response','adam_sde_scaled_susceptibility_bounds'],
 "R1/G2, NO"),
]
rowd={r['name']:r for r in rows}
w("| family | members | kinds / YES / PART | bespoke span lines per member (min / median / max; total) | note |\n|---|---|---|---|---|")
for t,m,note in fam:
    m=[x for x in m if x in rowd]
    if not m: continue
    sp=[rowd[x]['tot'] for x in m]
    kc=collections.Counter(rowd[x]['kind'] for x in m); mc=collections.Counter(rowd[x]['md'] for x in m)
    w(f"| {t} | {len(m)} | {dict(kc)}; YES {mc['YES']}, PART {mc['PART']} | {min(sp)} / {int(st.median(sp))} / {max(sp)}; {sum(sp)} | {note} |")
w('')
w("Per-member proof lines (name: lines) for the first family (the one a moment calculus would replace): "+', '.join(f"{x}: {rowd[x]['tot']}" for x in fam[0][1] if x in rowd)+'.\n')
w("Per-member for the symmetric-law bracket family: "+', '.join(f"{x}: {rowd[x]['tot']}" for x in fam[1][1])+'.\n')
w("Reading the spans: members of the first family have 2-18 bespoke lines because each identity theorem is a thin wrapper (e.g. trained_attention_glin 3, prefix_l2 2) over shared helpers kept in the area file or Proofs/Common; the real moment algebra for that family is inside Proofs/Linear.lean (343 lines, 2 claim-hosting files 437), Proofs/Attention.lean (293), Proofs/Pairing.lean (920, 2 files), Proofs/StreamMix.lean (2121). One schema (expand square, cross terms vanish by orthogonality/independence) would replace the ~140 bespoke lines plus the per-area helper copies (ESTIMATE of helper share not measured).\n")
open(R+'census3.md','w').write('\n'.join(out))
