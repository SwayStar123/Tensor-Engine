/- Appending an unread trailing instruction to a program leaves the limit of the earlier stages unchanged. -/
import TensorEngine.Proofs.AdamNet.MatVal
import TensorEngine.Proofs.Programs.General.X.MCalc

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX

/-- A function of the first k coordinates of N(0, I_(k+1)) integrates as under N(0, I_k) (no measurability needed). -/
lemma integral_stdPi_init {k : ℕ} (f : (Fin k → ℝ) → ℝ) :
    ∫ ξ, f (Fin.init ξ) ∂(stdPi (k + 1)) = ∫ u, f u ∂(stdPi k) := by
  have h := measurePreserving_piFinSuccAbove (fun _ : Fin (k + 1) => ProbabilityTheory.gaussianReal 0 1) (Fin.last k)
  have := h.integral_comp' (g := fun p : ℝ × (Fin k → ℝ) => f p.2)
  simp only [MeasurableEquiv.piFinSuccAbove_apply] at this
  rw [integral_fun_snd] at this
  simpa [stdPi, Fin.init, Fin.succAbove_last] using this


variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (D : ℕ → Prop)

/-- The parameters agree except at the scales of the instructions in D (slot 3 on the diagonal). -/
def AgreeP {m : ℕ} (θ θ' : ParG m) : Prop := ∀ q s t, ¬(q = 3 ∧ s = t ∧ D s) → pg θ q s t = pg θ' q s t

/-- Row states agree except the directions of the instructions in D. -/
def AgreeS {j : ℕ} (S S' : Fin j → Fin 2 → ℝ) : Prop := ∀ (s : Fin j) (q : Fin 2), (¬ D s ∨ q = 0) → S s q = S' s q

/-- No instruction in (k0, k), k0 ∈ D, shares a class with k0 or is of its opposite class: D's directions are never
    read. -/
def Quiet (k : ℕ) : Prop :=
  ∀ k0, D k0 → ∀ c, k0 < c → c < k → cls mat tr k0 ≠ cls mat tr c ∧ cls mat tr k0 ≠ oppClass mat tr c

variable {mat tr D}

lemma AgreeS.sg_eq {j : ℕ} {S S' : Fin j → Fin 2 → ℝ} (h : AgreeS D S S') {t : ℕ} (ht : ¬ D t) (q : Fin 2) :
    sg S q t = sg S' q t := by
  unfold sg
  split_ifs with hj
  · exact h ⟨t, hj⟩ q (Or.inl ht)
  · rfl

lemma Quiet.mono {k k' : ℕ} (h : Quiet mat tr D k') (hk : k ≤ k') : Quiet mat tr D k :=
  fun k0 hD c h1 h2 => h k0 hD c h1 (by omega)

/-- The instructions whose matrix is not used again before K are unread below K. -/
lemma quiet_unused (K : ℕ) : Quiet mat tr (fun k0 => ¬ usedLater mat K k0) K := fun k0 hD c h1 h2 => by
  have hm : mat c ≠ mat k0 := fun h => hD ⟨c, Finset.mem_Ioo.2 ⟨h1, h2⟩, h⟩
  exact ⟨fun h => hm ((cls_eq_iff mat tr).1 h).1.symm, fun h => hm ((cls_eq_opp_iff mat tr).1 h).1.symm⟩


section Rows

variable {m : ℕ} {θ θ' : ParG m} (hθ : AgreeP D θ θ') {j : ℕ} {S S' : Fin j → Fin 2 → ℝ} (hS : AgreeS D S S')
  (e : ℕ → ℝ)
include hθ hS

lemma aRow_quiet {s : ℕ} (hq : ∀ k0, D k0 → k0 < s → cls mat tr k0 ≠ oppClass mat tr s) :
    aRow mat tr θ S e s = aRow mat tr θ' S' e s := by
  unfold aRow
  refine congrArg (e s - ·) (Finset.sum_congr rfl fun t _ => ?_)
  by_cases h : cls mat tr t = oppClass mat tr s
  · have ht : ¬ D t := fun h0 => hq t h0 t.isLt h
    simp only [h, ite_true]
    rw [hθ 1 s t (by simp), hS.sg_eq ht]
  · simp [h]

lemma gamRow_quiet {s : ℕ} (hs : ¬ D s) (hq : ∀ k0, D k0 → k0 < s → cls mat tr k0 ≠ oppClass mat tr s) :
    gamRow mat tr θ S e s = gamRow mat tr θ' S' e s := by
  unfold gamRow
  rw [aRow_quiet hθ hS e hq, hθ 3 s s (by simp [hs]), hθ 0 s s (by simp)]
  refine congrArg (fun x => pg θ' 3 s s * (pg θ' 0 s s * aRow mat tr θ' S' e s + x)) (Finset.sum_congr rfl fun t _ => ?_)
  by_cases h : cls mat tr t = oppClass mat tr s
  · have ht : ¬ D t := fun h0 => hq t h0 t.isLt h
    simp only [h, ite_true]
    rw [hθ 2 s t (by simp), hS.sg_eq ht]
  · simp [h]

end Rows

lemma newG_quiet {k : ℕ} {θ θ' : ParG (k + 1)} (hθ : AgreeP D θ θ') {S S' : Fin k → Fin 2 → ℝ}
    (hS : AgreeS D S S') (e : ℕ → ℝ) (hQ : Quiet mat tr D (k + 1)) :
    newG mat tr θ S e = newG mat tr θ' S' e := by
  have hq : ∀ s, s ≤ k → ∀ k0, D k0 → k0 < s → cls mat tr k0 ≠ oppClass mat tr s :=
    fun s hs k0 hD h => (hQ k0 hD s h (by omega)).2
  unfold newG
  refine congrArg₂ _ (congrArg₂ _ ?_ ?_) ?_
  · refine Finset.sum_congr rfl fun s _ => ?_
    by_cases h : cls mat tr s = cls mat tr k
    · have hs0 : ¬ D s := fun h0 => (hQ s h0 k s.isLt (by omega)).1 h
      simp only [h, ite_true]
      rw [hθ 0 k s (by simp), gamRow_quiet hθ hS e hs0 (hq s (by omega))]
    · simp [h]
  · rw [hθ 0 k k (by simp), aRow_quiet hθ hS e (hq k le_rfl)]
  · refine Finset.sum_congr rfl fun t _ => ?_
    by_cases h : cls mat tr t = oppClass mat tr k
    · have ht : ¬ D t := fun h0 => hq k le_rfl t h0 t.isLt h
      simp only [h, ite_true]
      rw [hθ 2 k t (by simp), hS.sg_eq ht]
    · simp [h]

lemma newD_quiet {k : ℕ} {θ θ' : ParG (k + 1)} (hθ : AgreeP D θ θ') {S S' : Fin k → Fin 2 → ℝ}
    (hS : AgreeS D S S') (hk : ¬ D k) (hQ : Quiet mat tr D (k + 1)) :
    newD mat tr σ φ θ S = newD mat tr σ φ θ' S' := by
  have h4 : ∀ b : Fin k, pg θ 4 b b = pg θ' 4 b b := fun b => hθ 4 b b (by simp)
  unfold newD inpM
  simp only [le_refl, dite_true]
  rw [hθ 3 k k (by simp [hk])]
  refine congrArg (pg θ' 3 k k * ·) (congrArg₂ (· - ·) (congrArg₂ (fun a b => σ k * φ k a b) (funext h4)
    (funext fun c => hS _ 0 (Or.inr rfl))) (Finset.sum_congr rfl fun u _ => ?_))
  by_cases h : cls mat tr u = cls mat tr k
  · have hu : ¬ D u := fun h0 => (hQ u h0 k u.isLt (by omega)).1 h
    simp only [h, ite_true]
    rw [hθ 0 k u (by simp), hS.sg_eq hu]
  · simp [h]

lemma AgreeP.rest {k : ℕ} {θ θ' : ParG (k + 1)} (h : AgreeP D θ θ') : AgreeP D (restP θ) (restP θ') := by
  intro q s t hn
  have key : ∀ θ'' : ParG (k + 1), pg (restP θ'') q s t = if s < k ∧ t < k then pg θ'' q s t else 0 := by
    intro θ''
    by_cases hs : s < k
    · by_cases ht : t < k
      · simp [pg, restP, hs, ht, Nat.le_of_lt hs, Nat.le_of_lt ht]
      · simp [pg, ht]
    · simp [pg, hs]
  rw [key θ, key θ']
  split_ifs
  · exact h q s t hn
  · rfl

/-- The row state at stage k reads the parameters and earlier states only off k0's direction. -/
theorem stG_quiet : ∀ (k : ℕ) {θ θ' : ParG k}, AgreeP D θ θ' → Quiet mat tr D k → ∀ e : Fin k → ℝ,
    AgreeS D (stG mat tr σ φ k θ e) (stG mat tr σ φ k θ' e)
  | 0, _, _, _, _, _ => fun s => s.elim0
  | k + 1, θ, θ', hθ, hQ, e => by
      have ih := stG_quiet k hθ.rest (hQ.mono (Nat.le_succ k)) (Fin.init e)
      intro s q hq
      simp only [stG]
      induction s using Fin.lastCases with
      | last =>
        simp only [Fin.snoc_last, Fin.val_last] at hq ⊢
        have hG := newG_quiet hθ ih (eg e) hQ
        by_cases h0 : q = 0
        · subst h0
          simpa using hG
        · have hk : ¬ D k := by
            rcases hq with hq | hq
            · simpa using hq
            · exact absurd hq h0
          have hD := newD_quiet σ φ hθ ih hk hQ
          have h1 : q = 1 := by omega
          subst h1
          simpa using hD
      | cast s' =>
        simp only [Fin.snoc_castSucc, Fin.val_castSucc] at hq ⊢
        exact ih s' q hq

lemma inpM_quiet {m : ℕ} {θ θ' : ParG m} (h : ∀ b, pg θ 4 b b = pg θ' 4 b b) (k a : ℕ) :
    inpM σ φ θ k a = inpM σ φ θ' k a := by
  funext u
  unfold inpM
  simp only [h]

variable (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

lemma gram_quiet {k : ℕ} {θ θ' : ParG k} (hθ : AgreeP D θ θ') (hQ : Quiet mat tr D k) :
    gramG mat tr σ φ k θ = gramG mat tr σ φ k θ' := by
  have hz : zG mat tr σ φ k θ = zG mat tr σ φ k θ' := funext fun e => funext fun s =>
    stG_quiet σ φ k hθ hQ e s 0 (Or.inr rfl)
  funext a b
  unfold gramG
  simp only [hz, inpM_quiet σ φ (fun b => hθ 4 b b (by simp)) k a, inpM_quiet σ φ (fun b => hθ 4 b b (by simp)) k b]

/-- A new limit row reads the parameters only off D's scales (the horizon enters through the flag of k alone). -/
lemma newRowStar_quiet {Kh K' k : ℕ} {θ θ' : ParG k} (hθ : AgreeP D θ θ') (hQ : Quiet mat tr D (k + 1))
    (hf : ¬ D k → (usedLater mat Kh k ↔ usedLater mat K' k)) (t : Fin (k + 1)) (q : Fin 5)
    (hn : ¬(q = 3 ∧ k = t ∧ D k)) :
    newRowStar mat tr σ φ ψ Kh k θ t q = newRowStar mat tr σ φ ψ K' k θ' t q := by
  have hQk : Quiet mat tr D k := hQ.mono (Nat.le_succ k)
  have hz : zG mat tr σ φ k θ = zG mat tr σ φ k θ' := funext fun e => funext fun s =>
    stG_quiet σ φ k hθ hQk e s 0 (Or.inr rfl)
  have hS : ∀ e, AgreeS D (stG mat tr σ φ k θ e) (stG mat tr σ φ k θ' e) := stG_quiet σ φ k hθ hQk
  have h4 : ∀ b, pg θ 4 b b = pg θ' 4 b b := fun b => hθ 4 b b (by simp)
  have hg := gram_quiet σ φ hθ hQk
  have hi := inpM_quiet σ φ h4 k k
  have hq : ∀ k0, D k0 → k0 < (t : ℕ) → cls mat tr k0 ≠ oppClass mat tr t := fun k0 hD h => (hQ k0 hD t h (by omega)).2
  unfold newRowStar
  fin_cases q
  · simp [hg]
  · simp
  · have hI : ∀ ξ : Fin k → ℝ, aRow mat tr θ (stG mat tr σ φ k θ ξ) (eg ξ) t
        * inpM σ φ θ k k (zG mat tr σ φ k θ ξ) = aRow mat tr θ' (stG mat tr σ φ k θ' ξ) (eg ξ) t
        * inpM σ φ θ' k k (zG mat tr σ φ k θ' ξ) := fun ξ => by
      rw [aRow_quiet hθ (hS ξ) _ hq, hi, hz]
    simp only [Fin.reduceFinMk, Fin.isValue, Matrix.cons_val]
    refine if_congr Iff.rfl (congrArg₂ (· - ·) (integral_congr_ae (Filter.Eventually.of_forall hI))
      (Finset.sum_congr rfl fun u _ => ?_)) rfl
    by_cases h : cls mat tr u = cls mat tr k
    · have hu : ¬ D u := fun h0 => (hQ u h0 k u.isLt (by omega)).1 h
      simp only [h, ite_true, hg]
      refine congrArg _ (integral_congr_ae (Filter.Eventually.of_forall fun ξ => ?_))
      beta_reduce
      rw [aRow_quiet hθ (hS ξ) _ hq, (hS ξ).sg_eq hu]
    · simp [h]
  · simp only [Fin.reduceFinMk, Fin.isValue, Matrix.cons_val]
    by_cases h : (t : ℕ) = k
    · have hk : ¬ D k := fun h0 => hn ⟨by decide, h.symm, h0⟩
      simp only [h, true_and, hg]
      exact if_congr (hf hk) rfl rfl
    · simp [h]
  · simp only [Fin.reduceFinMk, Fin.isValue, Matrix.cons_val]
    simp only [h4, hz]

lemma AgreeP.grow {k : ℕ} {θ θ' : ParG k} (h : AgreeP D θ θ') {r r' : Fin (k + 1) → Fin 5 → ℝ}
    (hr : ∀ (t : Fin (k + 1)) q, ¬(q = 3 ∧ k = t ∧ D k) → r t q = r' t q) :
    AgreeP D (growP θ r) (growP θ' r') := by
  intro q s t hn
  by_cases hs : s < k + 1
  · by_cases ht : t < k + 1
    · rcases Nat.lt_succ_iff_lt_or_eq.1 hs with hs' | rfl
      · rcases Nat.lt_succ_iff_lt_or_eq.1 ht with ht' | rfl
        · have := h q s t hn
          simpa [pg, hs, ht, hs', ht', growP, Fin.snoc] using this
        · simp [pg, hs, ht, growP, Fin.snoc, hs']
      · simpa [pg, hs, ht, growP, Fin.snoc] using hr ⟨t, ht⟩ q hn
    · simp [pg, ht]
  · simp [pg, hs]

/-- **The limit parameters of two horizons differ only at the scales of the instructions in D**, when the matrix
    flags agree elsewhere and D's directions are unread (no later instruction of their class or opposite class). -/
theorem thetaStarG_horizon {Kh K' : ℕ} :
    ∀ k, Quiet mat tr D k → (∀ j < k, ¬ D j → (usedLater mat Kh j ↔ usedLater mat K' j)) →
      AgreeP D (thetaStarG mat tr σ φ ψ Kh k) (thetaStarG mat tr σ φ ψ K' k)
  | 0, _, _ => fun q s t _ => by simp [pg]
  | k + 1, hQ, hf => by
      have ih := thetaStarG_horizon k (hQ.mono (Nat.le_succ k)) fun j hj => hf j (Nat.lt_succ_of_lt hj)
      exact ih.grow fun t q hn => newRowStar_quiet σ φ ψ ih hQ (fun hk => hf k (Nat.lt_succ_self k) hk) t q hn

section Limit

variable {M' : ℕ} {mat' : ℕ → Fin M'}

/-- **A program with one more (unread) instruction has the same limit below it.** The limit G-vars of the first K
    instructions and their moments, from the horizon-K program on `mat` and the horizon-(K+1) program on `mat'`
    (the same matrices below K), agree when only D's flags change and D's directions are unread. -/
theorem limit_horizon {K K' : ℕ} (hK : K' = K + 1) (hle : K ≤ K') (hm : MatAgree mat tr σ mat' tr σ K)
    (hQ : Quiet mat' tr D K) (hf : ∀ j < K, ¬ D j → (usedLater mat' K j ↔ usedLater mat' K' j))
    (ξ : Fin K' → ℝ) :
    (∀ c < K, eg (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) fun i => ξ (Fin.castLE hle i)) c
      = eg (zG mat' tr σ φ K' (thetaStarG mat' tr σ φ ψ K' K') ξ) c) ∧
    ∀ b < K, pg (thetaStarG mat tr σ φ ψ K K) 4 b b = pg (thetaStarG mat' tr σ φ ψ K' K') 4 b b := by
  subst hK
  have hA := thetaStarG_horizon σ φ ψ (Kh := K) (K' := K + 1) K hQ hf
  have hv : thetaStarG mat tr σ φ ψ K K = thetaStarG mat' tr σ φ ψ K K := thetaStarG_val φ ψ hm K le_rfl
  refine ⟨fun c hc => ?_, fun b hb => ?_⟩
  · have hz := stG_quiet σ φ K hA hQ (fun i => ξ (Fin.castLE hle i)) ⟨c, hc⟩ 0 (Or.inr rfl)
    have h2 := zG_stage mat' tr σ φ ψ (K := K + 1) hle ξ ⟨c, hc⟩
    have h3 := zG_val φ (thetaStarG mat tr σ φ ψ K K) (fun i => ξ (Fin.castLE hle i)) hm
    simp only [eg, hc, hc.trans (Nat.lt_succ_self K), dite_true]
    rw [show zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) (fun i => ξ (Fin.castLE hle i)) ⟨c, hc⟩ = _ from
      congrFun h3 ⟨c, hc⟩, hv]
    exact hz.trans h2.symm
  · have h1 := hA 4 b b (by simp)
    have h2 := pg_thetaStarGM_stage mat' tr σ φ ψ (K := K + 1) hle 4 (s := b) (t := b) (hb) (hb)
    rw [hv, h1, h2]

/-- The first K coordinates of N(0, I_K') integrate as under N(0, I_K), K' = K + 1 (no measurability needed). -/
lemma integral_stdPi_restrict {K K' : ℕ} (hK : K' = K + 1) (hle : K ≤ K') (f : (Fin K → ℝ) → ℝ) :
    ∫ ξ, f (fun i => ξ (Fin.castLE hle i)) ∂(stdPi K') = ∫ u, f u ∂(stdPi K) := by
  subst hK
  exact integral_stdPi_init f

/-- Null sets of the first K coordinates (no measurability needed). -/
lemma stdPi_restrict_preimage {K K' : ℕ} (hK : K' = K + 1) (hle : K ≤ K') (S : Set (Fin K → ℝ)) :
    stdPi K' ((fun ξ i => ξ (Fin.castLE hle i)) ⁻¹' S) = stdPi K S := by
  subst hK
  have h := measurePreserving_piFinSuccAbove (fun _ : Fin (K + 1) => ProbabilityTheory.gaussianReal 0 1) (Fin.last K)
  have e : (fun ξ : Fin (K + 1) → ℝ => fun i : Fin K => ξ (Fin.castLE hle i)) ⁻¹' S
      = (MeasurableEquiv.piFinSuccAbove (fun _ => ℝ) (Fin.last K)) ⁻¹' (Set.univ ×ˢ S) := by
    ext ξ
    simp only [Set.mem_preimage, Set.mem_prod, Set.mem_univ, true_and, MeasurableEquiv.piFinSuccAbove_apply]
    simp [Fin.insertNthEquiv, Fin.castLE]
    exact Iff.rfl
  rw [e]
  show (Measure.pi fun _ : Fin (K + 1) => ProbabilityTheory.gaussianReal 0 1) _ = _
  rw [h.measure_preimage_equiv, Measure.prod_prod]
  simp [stdPi]

/-- A kernel site has no atom along a row of the first K coordinates of N(0, I_K'), K' = K + 1. -/
lemma noKinkAtom_restrict {K K' d : ℕ} (hK : K' = K + 1) (hle : K ≤ K') (u : (Fin K → ℝ) → Fin d → ℝ)
    (p : NonSmooth.PExpr d) :
    p.NoKinkAtom (stdPi K') (fun ξ => u fun i => ξ (Fin.castLE hle i)) ↔ p.NoKinkAtom (stdPi K) u := by
  induction p with
  | var j => exact Iff.rfl
  | comp g args ih => exact forall_congr' fun i => ih i
  | step κ ih =>
      refine and_congr ih ?_
      show (stdPi K') ((fun ξ i => ξ (Fin.castLE hle i)) ⁻¹' {ξ | κ.eval (u ξ) = 0}) = 0 ↔ _
      rw [stdPi_restrict_preimage hK hle]

end Limit

end TensorEngine.Programs.GenX
