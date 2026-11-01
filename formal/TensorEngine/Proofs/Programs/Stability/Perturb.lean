/- Stability of NETSOR⊤ programs under mean-square perturbations of their inputs (round 3).

   Two programs on the SAME matrices `Ws`, same matrix map `mat` and transpose map `tr`, different input maps
   `X X' : GenX.InMap`; G-var s of the program run to K instructions is `GenX.gvarsT mat tr X n K Ws i s`.
   Since g^k − g'^k = (1/√n) W (x̃^k − x̃'^k), on the event that W/√n has operator norm ≤ C,
   ms(g^k − g'^k) ≤ C² ms(x̃^k − x̃'^k) (`ms_op_sub_le`, also for transposed uses: `opNormLe_transpose`).

   STATEMENTS FOR USERS (namespace `TensorEngine.Programs.Stab`; `import TensorEngine.Proofs.Programs.Stability.Perturb`
   gives all of them; they live in Stability/Basic.lean (ms lemmas, `OpNormBoundC`, `MsApprox`, `BddInProb`,
   squeeze lemmas `tendsto_measure_zero_of_subset` (S ⊆ A ∪ B) / `tendsto_measure_zero_of_subset'` (S ⊆ A)),
   Stability/Transfer.lean (averages) and this file (programs). `OpNormBound M` is DISCHARGED for the Gaussian law:
   `opNormBound_holds M` and `opNormBoundC_eight M : OpNormBoundC M 8` in Stability/OpNorm.lean;
   Stability/Program.lean has `gvars_msClose'` (no OpNormBound hypothesis) and `gvars_msApprox64` (C² = 64)).
   LAW-PARAMETRIC: `OpNormBound`, `OpNormBoundC`, `MsApprox`, `MsToZero`, `BddInProb` take the law `P n` of the
   matrices as a last argument (default `matsLaw M n`) and every lemma holds for any family `P` of measures;
   below, `P` is shown only where it matters. Gaussian: `bilinear_tail`, `opNormBoundC_eight` and its users in
   Stability/Program.lean.

   * `OpNormBoundC M C P` : ∀ w : Fin M, P(¬ OpNormLe (blk Ws w / √n) C) → 0.
   * `MsApprox η V` : ∀ ε > 0, P(η + ε ≤ ms (V n Ws)) → 0   ("ms V ≤ η + o(1) in probability").
     `msApprox_zero_iff : MsApprox 0 V ↔ MsToZero V`;
     `MsApprox.mono`, `msApprox_add` (ms(a + b) ≤ 2 ms a + 2 ms b), `msToZero_add`, `msToZero_neg`,
     `msToZero_comm` (a − b vs b − a), `msToZero_of_le` (pointwise domination ms V ≤ c · ms U).

   * `gvars_msApprox (mat tr X X' K) (hC : OpNormBoundC M C P) (θ : ℕ → ℝ)
        (hin : ∀ k < K, (∀ s : Fin K, (s : ℕ) < k →
              MsApprox (C ^ 2 * θ s) (fun n Ws i => gvarsT mat tr X n K Ws i s - gvarsT mat tr X' n K Ws i s)) →
            MsApprox (θ k) (fun n Ws => xin X (gvarsT mat tr X n k Ws) k - xin X' (gvarsT mat tr X' n k Ws) k)) :
        ∀ s : Fin K, MsApprox (C ^ 2 * θ s) (fun n Ws i => gvarsT mat tr X n K Ws i s - gvarsT mat tr X' n K Ws i s)`
     (θ k is the user's bound on the input difference of instruction k; θ may be defined recursively from a
     modulus, since C is fixed first).
   * `gvars_msClose (hM : OpNormBound M P) (mat tr X X' K)
        (hin : ∀ k < K, (∀ s : Fin K, (s : ℕ) < k →
              MsToZero (fun n Ws i => gvarsT mat tr X n K Ws i s - gvarsT mat tr X' n K Ws i s)) →
            MsToZero (fun n Ws => xin X (gvarsT mat tr X n k Ws) k - xin X' (gvarsT mat tr X' n k Ws) k)) :
        ∀ s : Fin K, MsToZero (fun n Ws i => gvarsT mat tr X n K Ws i s - gvarsT mat tr X' n K Ws i s)`
     Inputs at stage k read the stage-k arrays; `gvars_restrict` (h : k ≤ K) rewrites them to the first k columns
     of the stage-K array, `gvars_col` is column k (the executed op on the input of k).
   * `gvars_msClose'` (Stability/Program.lean): the Gaussian case, the instance I = `ProbRate` of
     `Rate.gvars_msClose_I` (no OpNormBound hypothesis).

   * `BddInProb Y` : ∀ δ > 0 (ENNReal), ∃ B, eventually P(B < Y n Ws) ≤ δ  (tight / bounded in probability).
   * `avg_transfer (G G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ)
        (hd : ∀ s : Fin K, MsToZero (fun n Ws i => G n Ws i s - G' n Ws i s))
        (hb : BddInProb (fun n Ws => (∑ i, ‖G n Ws i‖ ^ 2) / n))
        (hf : Limits.PseudoLipschitz f L 1) :
        ∀ ε > 0, Tendsto (fun n => P n {Ws | ε ≤ |(∑ i, f (G' n Ws i)) / n - (∑ i, f (G n Ws i)) / n|})
          atTop (nhds 0)`   (‖·‖ is the sup norm of Fin K → ℝ, as in `PseudoLipschitz`).
   * `pseudoLipschitz_normSq : Limits.PseudoLipschitz (fun u : Fin K → ℝ => ‖u‖ ^ 2) 1 1`;
     `bddInProb_of_tendsto (c) (h : ∀ ε > 0, P(ε ≤ |Y n Ws − c|) → 0) : BddInProb Y`
     (with the master theorem applied to `pseudoLipschitz_normSq`, this gives `hb`).
   * `avg_limit_transfer hd (c2) (h2 : ∀ ε > 0, P(ε ≤ |(Σ ‖G_i‖²)/n − c2|) → 0) hf (c)
        (hc : ∀ ε > 0, P(ε ≤ |(Σ f(G_i))/n − c|) → 0) : ∀ ε > 0, P(ε ≤ |(Σ f(G'_i))/n − c|) → 0`
     (the limit of the first program's averages transfers to the second program).

   "In probability" uses the (outer) measure of the bad set; no measurability is needed. -/
import TensorEngine.Proofs.Programs.General.X.Base
import TensorEngine.Proofs.Programs.Stability.Basic

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.Stab

variable {M : ℕ} {P : (n : ℕ) → Measure (Idx M n → ℝ)}

/-! ### Columns of the executed program -/

section Cols

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap) {n : ℕ} (Ws : Idx M n → ℝ)

/-- The first k G-vars of the program run to K instructions are the program run to k instructions. -/
lemma gvars_restrict {k K : ℕ} (h : k ≤ K) :
    (fun i (c : Fin k) => GenX.gvarsT mat tr X n K Ws i (Fin.castLE h c)) = GenX.gvarsT mat tr X n k Ws := by
  induction K, h using Nat.le_induction with
  | base => rfl
  | succ K hK ih =>
      funext i c
      have hc : ∀ p, (Fin.castLE p c : Fin (K + 1)) = Fin.castSucc (Fin.castLE hK c) := fun p => rfl
      rw [hc]
      show Fin.snoc (α := fun _ => ℝ) (GenX.gvarsT mat tr X n K Ws i) _ (Fin.castSucc (Fin.castLE hK c)) = _
      rw [Fin.snoc_castSucc]
      exact congrFun (congrFun ih i) c

/-- G-var k of the program: the executed op on the input of k. -/
lemma gvars_col {k K : ℕ} (hk : k < K) (i : Fin n) :
    GenX.gvarsT mat tr X n K Ws i ⟨k, hk⟩
      = (if tr k then Ops.linearT (1 / Real.sqrt n) (blk Ws (mat k)) (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k)
        else Ops.linear (1 / Real.sqrt n) (blk Ws (mat k)) (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k)) i := by
  have h : GenX.gvarsT mat tr X n K Ws i (Fin.castLE (Nat.succ_le_of_lt hk) (Fin.last k))
      = GenX.gvarsT mat tr X n (k + 1) Ws i (Fin.last k) :=
    congrFun (congrFun (gvars_restrict mat tr X Ws (Nat.succ_le_of_lt hk)) i) (Fin.last k)
  refine h.trans ?_
  show Fin.snoc (α := fun _ => ℝ) (GenX.gvarsT mat tr X n k Ws i) _ (Fin.last k) = _
  rw [Fin.snoc_last]

end Cols

/-! ### The induction over instructions -/

/-- One instruction: inputs within θ ⇒ G-var within C² θ. -/
lemma gvar_step_msApprox (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : GenX.InMap) {K k : ℕ} (hk : k < K)
    {C : ℝ} (hC : OpNormBoundC M C P) {θ : ℝ}
    (hx : MsApprox θ (fun n Ws => GenX.xin X (GenX.gvarsT mat tr X n k Ws) k
      - GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k) P) :
    MsApprox (C ^ 2 * θ) (fun n Ws i =>
      GenX.gvarsT mat tr X n K Ws i ⟨k, hk⟩ - GenX.gvarsT mat tr X' n K Ws i ⟨k, hk⟩) P := by
  intro ε hε
  -- on the good event, ms(g − g') ≤ C² ms(x − x')
  have key : ∀ n (Ws : Idx M n → ℝ), OpNormLe (fun i j => blk Ws (mat k) i j / Real.sqrt n) C →
      ms (fun i => GenX.gvarsT mat tr X n K Ws i ⟨k, hk⟩ - GenX.gvarsT mat tr X' n K Ws i ⟨k, hk⟩)
        ≤ C ^ 2 * ms (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k
            - GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k) := by
    intro n Ws hW
    simp only [gvars_col mat tr X Ws hk, gvars_col mat tr X' Ws hk]
    exact ms_op_sub_le (tr k) _ _ _ hW
  rcases (sq_nonneg C).eq_or_lt with h0 | hpos
  · refine tendsto_measure_zero_of_subset' (fun n Ws hw => ?_) (hC (mat k))
    intro hW
    have h1 := key n Ws hW
    have h2 : C ^ 2 * θ + ε ≤ _ := hw
    rw [← h0, zero_mul] at h1 h2
    linarith
  · refine tendsto_measure_zero_of_subset (fun n Ws hw => ?_) (hC (mat k)) (hx (ε / C ^ 2) (by positivity))
    by_cases hW : OpNormLe (fun i j => blk Ws (mat k) i j / Real.sqrt n) C
    · right
      show θ + ε / C ^ 2 ≤ _
      have h1 := key n Ws hW
      have h2 : C ^ 2 * θ + ε ≤ _ := hw
      have h3 : C ^ 2 * (θ + ε / C ^ 2) = C ^ 2 * θ + ε := by rw [mul_add, mul_div_cancel₀ _ hpos.ne']
      have h4 : C ^ 2 * (θ + ε / C ^ 2) ≤ C ^ 2 * ms (GenX.xin X (GenX.gvarsT mat tr X n k Ws) k
          - GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k) := by linarith
      exact le_of_mul_le_mul_left h4 hpos
    · left; exact hW

/-- Quantitative program stability: if the input of every instruction k is within θ k in mean square
    (in probability) whenever the earlier G-vars are within C² θ s, then every G-var is within C² θ s. -/
theorem gvars_msApprox (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : GenX.InMap) (K : ℕ) {C : ℝ}
    (hC : OpNormBoundC M C P) (θ : ℕ → ℝ)
    (hin : ∀ k < K, (∀ s : Fin K, (s : ℕ) < k → MsApprox (C ^ 2 * θ s) (fun n Ws i =>
          GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s) P) →
        MsApprox (θ k) (fun n Ws => GenX.xin X (GenX.gvarsT mat tr X n k Ws) k
          - GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k) P) :
    ∀ s : Fin K, MsApprox (C ^ 2 * θ s) (fun n Ws i =>
      GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s) P := by
  have : ∀ k, ∀ s : Fin K, (s : ℕ) < k → MsApprox (C ^ 2 * θ s) (fun n Ws i =>
      GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s) P := by
    intro k
    induction k with
    | zero => intro s hs; exact absurd hs (Nat.not_lt_zero _)
    | succ k ih =>
        intro s hs
        rcases (Nat.lt_succ_iff.1 hs).lt_or_eq with hlt | heq
        · exact ih s hlt
        · obtain ⟨s, hsK⟩ := s
          simp only at heq
          subst heq
          exact gvar_step_msApprox mat tr X X' hsK hC (hin s hsK ih)
  exact fun s => this (s + 1) s (Nat.lt_succ_self _)

/-- Program stability: if the input of every instruction k is close in mean square (→ 0 in probability)
    whenever the earlier G-vars are, then every G-var difference → 0 in mean square, in probability. -/
theorem gvars_msClose (hM : OpNormBound M P) (mat : ℕ → Fin M) (tr : ℕ → Bool) (X X' : GenX.InMap) (K : ℕ)
    (hin : ∀ k < K, (∀ s : Fin K, (s : ℕ) < k → MsToZero (fun n Ws i =>
          GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s) P) →
        MsToZero (fun n Ws => GenX.xin X (GenX.gvarsT mat tr X n k Ws) k
          - GenX.xin X' (GenX.gvarsT mat tr X' n k Ws) k) P) :
    ∀ s : Fin K, MsToZero (fun n Ws i =>
      GenX.gvarsT mat tr X n K Ws i s - GenX.gvarsT mat tr X' n K Ws i s) P := by
  obtain ⟨C, hC⟩ := hM
  have h := gvars_msApprox mat tr X X' K hC (fun _ => 0) (fun k hk hs => by
    simp only [mul_zero] at hs ⊢
    exact msApprox_zero_iff.2 (hin k hk fun s hsk => msApprox_zero_iff.1 (hs s hsk)))
  intro s
  have := h s
  simp only [mul_zero] at this
  exact msApprox_zero_iff.1 this

end TensorEngine.Programs.Stab
