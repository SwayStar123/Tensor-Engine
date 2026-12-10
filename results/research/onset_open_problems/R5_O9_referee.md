# R5 referee of W09 (O9: mean-type k = 3, Adam / Lion, fresh batches)

Read and hand-checked only; no code run. Sources read: W09_O9.md, P452_referee_T3 §4, P452 T3 §2.5/§4, R2-C `C_jet2` §1.5, §2.1-2.6,
spec v2 Task 5. Notation as W09 (γ = η̂_W, b = η̂_v, c := γe₁₂, μ = y₂/y₁, q, D, Ψ, Θ).

## 0. Bottom line

The mathematics of W09 is correct at leading order: every closed form I re-derived agrees (master formula, T3 Props 4.2/4.3, R2-C M2,
Lion J, Lion log, Adam D, L_A, Lemma 1 constants, sign descent B_ml, SGD, CE-3, CE-5, EZ1, EZ2). Three genuine errors and three
over-labelled / under-hypothesised points need fixing (MUST-FIX 1-6). The headline "YES in the MM class" stands.

## 1. Verdict table

| Item | Verdict | Note |
|---|---|---|
| Master formula (★) | CONFIRMED | re-derived (§2). Cross-term paragraph is a sketch; exact decomposition replaces it (§3) |
| (★) → T3 Prop 4.3 (sign) | CONFIRMED | constants and sign agree; but the remainder is O(t³), not O(t⁴) (MUST-FIX 1) |
| (★) → T3 Prop 4.2 Lion value | CONFIRMED | 0.19947²·0.282095 = 0.0112237 (T3 prints 0.011225: rounding) |
| (★) → R2-C Thm M2 fixed batch | CONFIRMED | Lion D = 0, L = 0, M = cbφ(0)/(1+κ); Adam gate (1-q_d)c²p(0)/2, L = dbcφ(0), −d b log b and (log2−γ_E) terms match |
| Lion μ>0 closed t² (J) | CONFIRMED | |
| Lion μ<0: −L_L t² log(1/t), L_L > 0 | CONFIRMED | sign, constant 4, absent at fixed batch |
| Adam D(ρ), sign of D, L_A | CONFIRMED | q′ and D re-derived; log origin differs from the brief (§4) |
| Lemma 1 and the full constant (K_Ψ) | CONFIRMED | ½E₁(ε²/2) constant checked |
| Q2 Lion nonzero ∀ Σ_X ≻ 0, ∀ μ | CONFIRMED (relu-Gaussian) | certificate needs Σ_X ≻ 0, not r > −1 (MUST-FIX 4) |
| Q2 Adam μ<0; μ>0,b=0,β₂≥β₁² | CONFIRMED | |
| Q2 Adam Z_A, witness Σ_X→all-ones | CONFIRMED, wording wrong | "extends continuously by 0 to the boundary" is false at the edge {x₁=x₂=0} (SHOULD-FIX) |
| EZ1 antipodal read | CONFIRMED | |
| EZ2 Lion b=0, μ>0, e_b = 0 | CONFIRMED | classification incomplete; "Adam Δ_Ψ ≠ 0" needs β₂ ≥ β₁² |
| CE-3 (r₁₂ = −½, b = 3γ/(2√(2π))) | CONFIRMED | arithmetic checked |
| CE-5 (Lion repeated feature) | CONFIRMED | Ψ misprinted by a constant (nit) |
| Sign descent, all terms ≥ 0 | CONFIRMED | indexing of K vs k is off by one in the text |
| SGD k = 3 closed form | CONFIRMED | |
| P(H₁>0 \| H₂=0) = ½ exactly | CONFIRMED | centred jointly Gaussian pair |
| Lemma S′ "null set satisfied for (RG)" | REFUTED as stated | atom {X₁=X₂=0} has positive mass (MUST-FIX 2) |
| Engine: sign-pattern certificate | PARTLY | needs Σ_X ≻ 0 and a frozen-column premise (MUST-FIX 4, 5) |
| New premises | PARTLY | MEAN_K3_DATA needed; the other two are exceptions to it, not premises (MUST-FIX 6) |

## 2. Re-derivation of (★) (hand)

Rows i = 1..n iid given columns; (H₁,H₂,H*) = Wx(ξ_a) ~ N(0,σ_H²Σ_H), V ⊥ H. y₁ > 0 WLOG ((y,V)→(−y,−V) fixes h, μ).
Gradient entry g_{l,ij} = r_{l,i}X_{l,j}, r_{l,i} = χ_l v_{l−1,i} ψ′(h_i^{(l)}) (rank one).
- Step 1 is sign for sign/Lion/Adam (Lion arg (1−β₁)g₁; Adam m̂/√v̂ = g/|g|). ΔW₁ = −(tγ/n) sgn r₁ sgn X₁ⱼ, so for alive rows (H₁>0, χ₁<0, sgn r₁ = −sgn V):
  Δ₁h(ξ₂) = tγ sgnV E[sgnX₁X₂] = t c sgnV, c := γe₁₂ (exact LLN; step 1 is sign at every t). Δv₁ = −tb sgn(χ₁ψ(H₁)) = +tb. H₁ ≤ 0 rows: g₁ = 0, v₁ = V, h₁(ξ₂) = H₂.
- Step 2 is positively 0-homogeneous and odd in the pair: Q = sgn(r₁) Q⁽²⁾(X₁ⱼ, λX₂ⱼ), λ = r₂/r₁ = (χ₂/χ₁)(v₁/V)A₂ = μ_t(1+tb/V)A₂, A₂ = 1{H₂ + tc sgnV > 0}.
  Lion arg: β₁(1−β₂)g₁ + (1−β₁)g₂ = (1−β₁)r₁(κX₁ + λX₂), κ = β₁(1−β₂)/(1−β₁). Adam (bias-corrected, ε=0): m̂ = (β₁g₁+g₂)/(1+β₁), v̂ = (β₂g₁²+g₂²)/(1+β₂).
- m₂ = −tγ E_rows[sgn r₁ (e₁* + Ψ(λ))] over H₁>0; the H₁≤0 rows have history (0,g₂), Q = q_b sgn r₂ (Adam) / sgn r₂ (Lion), V-odd, mean 0; e₁* term V-odd.
  So m₂ = tγ E[1{H₁>0} sgnV Ψ(λ)], Ψ(λ) = E_X[Q⁽²⁾(X₁,λX₂)X*]. χ₁ → −y₁, χ₂ = f₁(ξ₂) − y₂ with f₁ − f₀ = Θ(t), so μ_t = μ + O(t), deterministic at n = ∞.
- Gate (b = 0): V>0 gives A₂ = 1{H₂>−tc}, V<0 gives 1{H₂>tc}; E_V[sgnVΨ] = ½Δ_Ψ on |H₂|<tc, else 0. P(H₁>0,|H₂|<tc) = tc p(0) + O(t³) (P(H₁>0|H₂=h) = ½ + odd). Term t²γ c Δ_Ψ p(0)/2 ✓.
- Readout (c = 0): tγP₁₂R(t), R = ∫₀^∞φ(v)[Ψ(μ(1+tb/v)) − Ψ(μ(1−tb/v))]dv ✓.
- Sign descent: Ψ = sgnλ e₂*, R = 2sgnμ e₂*(Φ(tb)−½): (★) = t²γe₂*[γe₁₂p(0)/2 + 2bφ(0)P₁₂] = T3 Prop 4.3 (c₂* = γe₂*, c₁₂ = γe₁₂) ✓. T3's exact three-stratum formula
  ½P(H₂>−tc) + (½−2Φ(−tb))P(H₂>tc), expanded: ½[P(−)−P(+)] + (2Φ(tb)−1)P(+) ✓.
- Lion check: Δ_Ψ = Ψ(μ)−Ψ(0) = E[1{X₁=0<X₂}X*] = e_b (μ>0) ✓; e₁₂ = e_b = 0.19947 for e₁,e₂,e₂, p(0) = 1/√π: 0.0112237 ✓.
- Gaussian integrals re-derived by Stein: e_{2*} = (1+r)/(2√(2π)) (r = 1: 1/√(2π) ✓, r = −1: 0 ✓); E[X₁X₂] = [√(1−r²)+r(π−arccos r)]/(2π) ✓, r_H = 2E[X₁X₂] ✓;
  E[X*1{Z₁>0,Z₂>0}] formula (three Stein terms, partial correlations) ✓; e_b > 0 ✓.

## 3. Exact decomposition (replaces the "mass count" paragraph of Thm 1)

At n = ∞ everything is deterministic: c, b, μ_t are constants, A₂ depends on (H₂, sgnV) only, and V ⊥ H. Splitting by H₂ gives, for c > 0 and EVERY t (no cross-term estimate):

  m₂/(tγ) = P(H₁>0, H₂>tc)·R_t(μ_t) + P(H₁>0, |H₂|<tc)·[½Δ_Ψ(μ_t) + S_t],
  S_t := ∫₀^∞φ(v)[Ψ(μ_t(1+tb/v)) − Ψ(μ_t)]dv (strip: V>0 alive, V<0 dead, so λ = 0 and Ψ(0) enters with no b).

R_t = O(t log(1/t)), S_t = O(t log(1/t)) (Lemma-1 proof), P(H₁>0,H₂>tc) = P₁₂ − O(t), strip mass = tcp(0) + O(t³), μ_t − μ = O(t) with Θ, Δ_Ψ Lipschitz in μ.
Hence m₂ = t²γcΔ_Ψp(0)/2 + tγP₁₂R_t(μ) + O(t³ log(1/t)): (★) with a proved remainder. For Lion μ>0, S_t = 0 (Ψ constant on λ>0) and R_t = tbφ(0)J + O(t³), remainder O(t³).
Same split with c<0 (sign flips). This needs only the n = ∞ row law, which is exact; the column LLN (Lemma S′) is the single remaining analytic input.

## 4. Attack on the new claims

**Lion μ<0.** Ψ(−u) = E[1{X₁>0}X*] − e_b − 2E[1{X₁,X₂>0, uX₂>κX₁}X*] =: G(u). G′(u) = −2E[X₂X*δ(κX₁−uX₂)1{X₁X₂>0}] < 0 (positive density on the ray X₂/X₁ = κ/u inside the
cone; Σ_X ≻ 0). Θ(μ) = μΨ′(μ) = |μ|G′(|μ|) < 0 (Ψ increasing in λ, λ < 0). Lemma 1: R = 2tbφ(0)Θ log(1/t) = −4|μ|tbφ(0)E[…]log(1/t). L_L > 0 ✓.
Fixed batch X₁=X₂: Ψ = a·sgn(κ+λ), G′ = 0 off u = κ: no log (CE-5 recomputed: R = −2aφ(0)tb|μ|/(κ−|μ|) for |μ|<κ, −2aφ(0)tb|μ|/(|μ|−κ) for |μ|>κ ✓).
Gate b = 0: Δ_Ψ = −e_b − 2E[1{X₁,X₂>0,|μ|X₂>κX₁}X*] < 0 ✓.

**Origin of the log (correcting the brief).** It is NOT the near-cancellation region of the Adam step-2 map (its zero λ*(β), T3 Prop 2.5, never enters: Θ is just sampled at ρ = μX₂/X₁).
It is the readout shift: λ = μ(1+tb/V) is a relative perturbation tb/V of the row ratio, with sgnV·(odd perturbation) = even, ∫_{2tb}dv/v = log(1/t). The same mechanism as R2-C
("readout perturbation does not flip with v₀"), contrasted with the kink perturbation which is odd and gives a principal value. The cancellation zero is irrelevant to L_A.

**Adam.** q = (a₁+a₂ρ)/√(w₁+w₂ρ²); q′ = [a₂w₁ − a₁w₂ρ]/(w₁+w₂ρ²)^{3/2}, a₂w₁ − a₁w₂ρ = (β₂−β₁ρ)/((1+β₁)(1+β₂)) ✓, so
D(ρ) = ρq′ = ρ(β₂−β₁ρ)√(1+β₂)/((1+β₁)(β₂+ρ²)^{3/2}) ✓; D(1) = d ✓; D < 0 ∀ρ<0, D > 0 on (0,β₂/β₁), D(0) = D(±∞) = 0.
Ψ(λ) four-case split ✓. q_b ≥ q_d ⇔ 1 ≥ β₁/√β₂ ⇔ β₂ ≥ β₁² ✓; q increasing on (−∞,β₂/β₁), then decreasing to q_b ✓.
Edge: β₂ = 0 (allowed with β₁ = 0, "(E)") gives D ≡ 0 and q_d = 0/0; exclude β₂ = 0 from the Adam theorem (it is sign descent).
Z_A: analytic on the connected set {Σ_X ≻ 0} × (0,∞) (complex ρ = μ_c r, |arg μ_c| < π/4 gives |β₂+ρ²| ≥ β₂ uniformly); witness limit D(μ)/√(2π). The limit argument is right
(limit law lives on the diagonal; the integrand is bounded by C·x*, continuous at every point of the limit support including the origin), but the stated reason is wrong: the function
1{x₁x₂>0}x*D(μx₂/x₁) has no limit at points (0,0,x*>0). For β₁ = 0, D > 0 on ρ>0 so Z_A = ∅ (β₂/β₁ = ∞).
Atomless μ and a.c. Σ_X suffice (a.e. Σ the μ-slice has isolated zeros).

**Exact zeros.** EZ1: Q⁽²⁾(X₁,0) = q_d sgnX₁ (Adam), sgn(κX₁) (Lion), 0 (sign), all λ-independent, so the row term is sgn(r₁)f(H,X) with f ⊥ V: exact 0 ✓.
EZ2: b = 0, μ_t > 0 ⇒ λ ≥ 0, X*>0 ⇒ X₁>0 (e_b = 0) ⇒ κX₁+λX₂ > 0, Ψ constant ⇒ exact 0 ✓. e_b = 0 holds on the whole cone ξ* ∈ cone{ξ₁, −ξ₂} (e.g. Z* = aZ₁ − |β|Z₂), not only ξ* ∥ ξ₁.
CE-3: e₁₂ = −½√(2/π), p(0) = φ(0), P₁₂ = ¼ − 1/12 = 1/6; √(2/π)/√(2π) = 1/π so bracket = −γ/(4π) + b/(3√(2π)); zero at b = 3γ/(2√(2π)) ✓.

**Sign descent any K.** B_ml derived independently: v_{l−1} = V + tbS_l (S_l = Σ_{m<l}s_mA_m), h_{l−1}(ξ_l) = H_l + t sgnV Σ_{m<l}s_m c_ml A_m; E_V gives flip 2tbφ(0)S_lA_l and gate
t p_{H_l}(0)Σ s_m c_ml P(H_m>0|H_l=0) ✓; K = 2 recovers Prop 4.3; fixed batch Σ(l−1) = C(K,2) ✓. All terms ≥ 0 for same-sign labels, relu columns ✓.
**SGD k = 3:** E[VA₂] = a p(0)·½·… with a = tη_Wy₁κ₁₂ (∫φ(u)p(au)du), E[relu(H₁)1{H₂>0}] = σ_H(1+r_H)/(2√(2π)) ✓.

## 5. Hypotheses honestly stated?

- (C) "weak convergence of the column law" is insufficient and the null-set condition is false for relu columns: {X₁=X₂=0} has mass ¼+arcsin(r₁₂)/(2π) > 0 and Q⁽²⁾(0,0) = 0 differs
  from its neighbours (±1), with X* > 0 on it. In (RG) the columns are iid draws; Ψₙ(λ) = n⁻¹ΣF(Xⱼ;λ) → Ψ(λ) uniformly in λ by SLLN + Glivenko-Cantelli (F(·;λ) is of half-space type),
  using the exact zeros. State (C) as "iid columns, or convergence of the zero pattern together with the positive parts".
- The "mass count" is replaced by §3 (exact). "PROVED" in §1 should read "PROVED for (RG) with iid columns".
- 3d (trained upstream) is CONJECTURE, correctly labelled in W09, but §8 uses the result for engine cells whose columns come from trained layers without saying so (MUST-FIX 5).

## 6. MUST-FIX

1. §4(S) "+ O(t⁴)" is false. Exact: m₂ = t c₂*[½(P(H₁>0,H₂>−tc)−P(H₁>0,H₂>tc)) + (2Φ(tb)−1)P(H₁>0,H₂>tc)], and P(H₁>0,H₂>tc) = P₁₂ − tc p(0)/2 + O(t²) gives a t³ term
   −t³c₂*bcφ(0)p(0). Corrected: "m₂ = t²γ sgn(μ)e₂*[γe₁₂p(0)/2 + 2bφ(0)P₁₂] + O(t³), with the t³ coefficient −sgn(μ)γ²e₂*e₁₂ bφ(0)p(0) for b,c>0."
2. Lemma S′ / (C): replace by "columns iid given the ξ's (RG); Ψₙ → Ψ uniformly on compacts of λ ≠ 0 by SLLN and Glivenko-Cantelli, atoms at 0 being exact." Delete "null for (RG)" (false for relu columns).
   §10(2)'s "satisfied for RG" likewise. Thm 1 label: "PROVED for (RG)", remainder by §3.
3. Thm 1 cross-term paragraph: insert the exact decomposition of §3; state remainder O(t³ log(1/t)) (O(t³) for Lion μ>0).
4. Engine certificate (§8 ii): "rational Gram test r > −1" is correct only for sign descent / SGD / Lion b>0, μ>0 (pairs e₂*, e₁₂, J). The triple objects e_b (Lion b=0, μ>0)
   and E[X₂X*δ(·)] (Lion μ<0), Δ_Ψ (Adam) need Σ_X ≻ 0 (rational leading minors). Counterexample to pairwise: Z* = (Z₁−Z₂)/√2, all pairwise r > −1 but e_b = 0.
   Statement: "certified nonzero iff every term is of one sign and the Gram needed by the nonvanishing term is positive definite (pair: r > −1; triple: Σ_X ≻ 0)".
5. Add an explicit premise FROZEN_COLUMNS for the rule: the cell's input columns (the features X) are iid relu-of-Gaussian with Gram Σ_X and unaffected at O(t) by training of upstream parameters.
   In a network where the layers feeding the gate also train, the result rests on W09 3d (CONJECTURE: X-law perturbation changes M, not L) and must be reported "stated", not certified.
   Also record: Adam/Lion at ε>0 and AdamW decay are outside (E).
6. Premises: keep MEAN_K3_DATA only. ANTIPODAL_READ and READ_IS_STEP1_INPUT are the explicit exceptions to it (probability 0 for atomless ν, positive for atoms), i.e. data-event
   refusals ("3 ∉ K_S on this event", never K_S = ∅, per P452 §7); they are not additional assumptions the engine may make. If kept, name them as refusal events, not premises.

## 7. SHOULD-FIX

1. §7 3a index: m_K is after K steps and is the cell at step k = K+1 (§2: 3 ∈ K_S ⇔ m₂ ≠ 0). Write "m_K ≠ 0 for K ≥ 2, i.e. every k ≥ 3 ∈ K_S; k = 2 ∉ K_S (m₁ = 0)".
2. Thm 3 item 4: replace "extends continuously by 0 to the boundary" by "bounded by C x*, continuous at every point of the support of the limit law (the diagonal), including the origin".
3. EZ2: "(or any ξ* ∈ cone{ξ₁,−ξ₂})"; "Adam at the same data has Δ_Ψ ≠ 0" only for β₂ ≥ β₁² (otherwise a hypersurface).
4. Define e₁₂ := E[sgnX₁X₂], e₂* := E[sgnX₂X*] (equal to the 1{·>0} versions for relu); in CE-3 it is E[sgnZ₁Z₂] = √(2/π) r₁₂.
5. CE-5: Ψ(λ) = a·sgn(κ+λ) (the "1+" constant is spurious; Δ_Ψ and all conclusions unchanged).
6. Adam theorem: assume β₂ > 0.
7. T3 Prop 4.2 comparison: report 0.0112237, "T3's 0.011225 (rounded)".
8. §1 "PROVED" lines should carry the hypothesis tag (RG, iid columns, frozen features) in the verdict, as the engine copies the verdict.
9. The label sign: certified for sign/Lion/SGD with no sgn μ premise (coefficient nonzero for both signs); only Adam needs the label-ratio sign. Say so; it removes a premise from §8(i).

## 8. Best statements for RESULT.md (MM-FB, B = 1, relu gate, relu-Gaussian iid columns Σ_X ≻ 0, frozen features, ε = 0, step-1 sign, n→∞ then t→0)

**R1 (master formula).** With c = γE[sgnX₁X₂] ≥ 0 and Ψ(λ) = E[Q⁽²⁾(X₁,λX₂)X*]:
 m₂ = t²γcΔ_Ψp(0)/2 + tγP₁₂R_t + O(t³ log(1/t)), Δ_Ψ = Ψ(μ)−Ψ(0), R_t = ∫₀^∞φ(v)[Ψ(μ(1+tb/v))−Ψ(μ(1−tb/v))]dv (exact decomposition §3).
**R2 (log law).** If Ψ is bounded, C¹ off 0, Θ = λΨ′ bounded and Hölder at μ: R_t = 2tbφ(0)Θ(μ)log(1/t) + O(t); the log comes from the 1/|V| relative readout shift of the row ratio.
**R3 (coefficients).**
- sign: m₂ = t²γ sgnμ e₂*[γe₁₂p(0)/2 + 2bφ(0)P₁₂] + O(t³).
- Lion μ>0: m₂ = t²[γ²e₁₂e_b p(0)/2 + γbφ(0)P₁₂J] + O(t³), J = 2μE[X*X₂/(μX₂+κX₁)] ≥ 0.
- Lion μ<0: m₂ = −L_L t² log(1/t)(1+o(1)), L_L = 4γbφ(0)P₁₂|μ|E[X₂X*δ(κX₁−|μ|X₂)1{X₁X₂>0}] > 0 (b>0); b = 0: m₂ = t²γ²e₁₂Δ_Ψp(0)/2 < 0 with Δ_Ψ = −e_b − 2E[1{X₁,X₂>0,|μ|X₂>κX₁}X*]. No log at a fixed batch.
- Adam: m₂ = L_A t² log(1/t) + O(t²), L_A = 2γbφ(0)P₁₂Θ_A, Θ_A = E[1{X₁X₂>0}X*D(μX₂/X₁)], D as above (β₂>0).
**R4 (nonvanishing).** Lion: ≠ 0 for every Σ_X ≻ 0, every μ ≠ 0, b ≥ 0 (certificate: Σ_X ≻ 0, or pairs r > −1 when b>0, μ>0). Adam: ≠ 0 for μ<0 (any b), and for μ>0, b = 0, β₂ ≥ β₁²;
 for μ>0, b>0 off the null analytic hypersurface Z_A = {Θ_A = 0} (witness Σ_X→all-ones: Θ_A → D(μ)/√(2π) ≠ 0 iff μ ≠ β₂/β₁; empty for β₁ = 0).
**R5 (exact zeros, every t).** EZ1: X*X₂ ≡ 0 (ξ* = −cξ₂, c>0): m₂ ≡ 0 for sign, Lion, Adam, any b. EZ2: Lion, b = 0, μ>0, e_b = 0: m₂ ≡ 0. Both are data-event zeros.
**R6 (sign descent, SGD).** m_K = t²Σ_{2≤l≤K}s_lc_{l*}Σ_{m<l}s_mB_ml + O(t³), B_ml = c_mlp_{H_l}(0)·½ + 2bφ(0)P(H_m>0,H_l>0): every k = K+1 ≥ 3 ∈ K_S for same-sign labels.
 SGD: m₂ = t²η_Wκ₂*y₁y₂[η_Wκ₁₂p(0)/2 + η_vσ_H(1+r_H)/(2√(2π))] + O(t³).
**R7 (status).** Closed for MM with iid relu-Gaussian columns. Open: Adam on Z_A (M_A), k ≥ 4 (two-ratio Prop L), Muon, trained upstream (3d), non-relu ψ (Lemma L2 assumption).

## 9. Engine consequences, summarised

Item-3 rewrite: sound under MUST-FIX 4-6 and the FROZEN_COLUMNS premise. Sign-pattern certificates are needed (they decide Lion at every Gram with no data premise) but must test Σ_X ≻ 0
(triples) or r > −1 (pairs) as the term demands. MEAN_K3_DATA needed (Adam μ>0, b>0). Other two names redundant as premises. K_S∋3 claims remain "p₃(t) → 1, no data-uniform t₀" (T3 Ex 1.6).
