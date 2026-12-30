/- Positive cotangent rows on a tape with moment feedback. Only the
   plain homogeneous subclass also gets the bounded-gain lift. -/
import TensorEngine.Proofs.Core.NetsorReadout
import TensorEngine.Proofs.Core.NetsorTrainGauge

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.NonSmooth
  TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate TensorEngine.Core.Cert

variable {p : Prog} {μ : Model}

/-- A transpose is the first use of its matrix in its direction. Moment
    instructions occupy slots, but use the dummy matrix, never this one. -/
theorem Prog.bwd_first (hU : p.unshared = true) {j : ℕ} (hj : p.forward ≤ j)
    (hjl : j < p.instrs.length) (hjg : p.instrs[j].mom = false) :
    ∀ t < p.gStage μ.dOut j, cls (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr t ≠
      cls (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.gStage μ.dOut j) := by
  intro t ht hcl
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hcl
  have hw := Prog.unshared_wf hU
  have orient (k : ℕ) (hk : k < p.instrs.length) (hkg : p.instrs[k].mom = false) :
      (p.denote p.zeroVec μ).tr (p.gStage μ.dOut k) = decide (p.forward ≤ k) := by
    obtain ⟨i, hi, -, ho⟩ := hw.instr k hk
    obtain rfl : i = p.instrs[k] := (List.getElem?_eq_some_iff.mp hi).2.symm
    have hs := p.stage_gvar (z := p.zeroVec) μ hw.fwd hi hkg
    simp only [Prog.denote, Tape.denote, hs, (ho hkg).1]
  rw [orient j hjl hjg, decide_eq_true hj] at htr
  have he := congrArg Fin.val hm
  rw [Prog.instr_mat hU hjl, if_neg (by simp [hjg])] at he
  have hlt := Prog.unshared_mat hU j hjl hjg
  by_cases hv : t < p.vectors μ
  · rw [Prog.vec_mat hv] at he
    omega
  by_cases hr : p.vectors μ + p.forward ≤ t ∧ t < p.vectors μ + p.forward + μ.dOut
  · have hs := Prog.mom_stage_eq (μ := μ) hw.fwd hr.1 hr.2
    simp [Prog.denote, Tape.denote, hs] at htr
  obtain ⟨k, hk, rfl⟩ : ∃ k < j, p.gStage μ.dOut k = t := by
    simp only [Prog.gStage, Prog.vectors, not_lt.mpr hj, ite_false] at ht
    unfold Prog.vectors at hv hr
    by_cases h : t < p.vecs.length + μ.dOut + p.forward
    · refine ⟨t - (p.vecs.length + μ.dOut), by omega, ?_⟩
      simp only [Prog.gStage]
      split <;> omega
    · refine ⟨t - (p.vecs.length + μ.dOut) - μ.dOut, by omega, ?_⟩
      simp only [Prog.gStage]
      split <;> omega
  have hkl := hk.trans hjl
  rw [Prog.instr_mat hU hkl] at he
  split at he
  · omega
  · rename_i hkg
    have hkg' : p.instrs[k].mom = false := by simpa using hkg
    have hsep := Prog.unshared_sep hU hkl hjl hk he hkg' hjg
    rw [orient k hkl hkg', decide_eq_true_eq] at htr
    omega

/-- What the backward limit route reads: an unshared, Gaussian-forward compiled program with nonzero base constants,
    a continuous loss gradient that is nonzero at the zero readout, and no kinks in the limit. -/
structure Prog.Env (p : Prog) (μ : Model) : Prop where
  unshared : p.unshared = true
  gaussFwd : p.atInit.gaussFwd = true
  vjpFree : p.readout.vjpFree = true
  good : p.Good
  /-- Nonzero base constants. A zero-start vector's is its column's multiplier: its column is κ times its row, which
      starts at 0 and steps at effective rate κ²η. -/
  kappa : ∀ q < p.params.length, μ.κ q ≠ 0
  loss : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q
  noKink : p.NoKink μ
  gradient : ∃ r, μ.loss (fun _ => 0) r ≠ 0

/-- The sum of a linear form over distinct coordinates leads in each coordinate with a nonzero coefficient. -/
theorem lead_sum {a d : ℕ} (ι : Fin d → Fin a) (hι : Function.Injective ι) (c : Fin d → ℝ) (r0 : Fin d)
    (h0 : c r0 ≠ 0) : Lead (ι r0) fun ξ => ∑ r, c r * ξ (ι r) := by
  refine ⟨PB.finset_sum _ fun r _ => (PB.const _).mul (PB.coord _), fun ξ =>
    ⟨c r0, ∑ r, c r * ξ (ι r) - c r0 * ξ (ι r0), h0, fun x => ?_⟩⟩
  have key : ∀ r, c r * Function.update ξ (ι r0) x (ι r) =
      c r * ξ (ι r) + if r = r0 then c r0 * (x - ξ (ι r0)) else 0 := by
    intro r
    by_cases h : r = r0
    · subst h
      simp
      ring
    · simp [Function.update_of_ne (fun e => h (hι e)), h]
  simp only [key, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, if_true]
  ring

/-- The pivot of stage `s` is its own coordinate's slope in every later row. -/
theorem Spec.pg_diag {M : ℕ} (S : Spec M) {a s : ℕ} (hs : s < a) : pg (S.star a) 0 s s = S.pivotStar s := by
  rw [pg_thetaStarGM_stage _ _ _ _ _ (Nat.succ_le_of_lt hs) 0 (Nat.lt_succ_self s) (Nat.lt_succ_self s)]
  show pg (growP (thetaStarG _ _ _ _ _ _ s) _) 0 s s = _
  rw [pg_growP_new _ _ 0 (Nat.lt_succ_self s)]
  rfl

/-- The limit moments a stage reads at its readout coordinates are zero. -/
theorem Prog.coord_mom_y (h : p.Env μ) {s : ℕ} (hs : p.vectors μ + p.forward + μ.dOut ≤ s) (r : Fin μ.dOut) :
    coord (fun c : Fin s => pg ((p.denote p.zeroVec μ).star s) 4 c c) (p.yStage μ.dOut r) = 0 := by
  have hy : p.yStage μ.dOut r < s := by
    simp only [Prog.yStage, Prog.vectors] at hs ⊢
    omega
  simp only [coord, hy, dite_true]
  rw [pg_star4_eq _ _ _ _ _ hy]
  exact Prog.mstar_y h.unshared h.good h.vjpFree r.2

/-- A nonzero loss gradient at fixed moments makes the seed lead in a readout coordinate. -/
theorem Prog.seed_lead_at (hU : p.unshared = true) {s a : ℕ} (hs : p.vectors μ + p.forward + μ.dOut ≤ s)
    (m : Fin a → ℝ) (hne : ∃ r, μ.loss (fun r' => μ.κ p.scale * coord m (p.yStage μ.dOut r')) r ≠ 0) :
    ∃ t : Fin s, Lead t fun ξ =>
      (p.lower μ.dOut .seed).eval μ (coord ((p.denote p.zeroVec μ).row s ξ)) (coord m) 0 := by
  obtain ⟨r0, hr0⟩ := hne
  have hv : ∀ r : Fin μ.dOut, p.vecs.length + r < s := fun r => by
    simp only [Prog.vectors] at hs
    omega
  refine ⟨⟨p.vecs.length + r0, hv r0⟩, ?_⟩
  have key : (fun ξ : Fin s → ℝ => (p.lower μ.dOut .seed).eval μ (coord ((p.denote p.zeroVec μ).row s ξ)) (coord m) 0) =
      fun ξ => ∑ r : Fin μ.dOut,
        μ.loss (fun r' => μ.κ p.scale * coord m (p.yStage μ.dOut r')) r * ξ ⟨p.vecs.length + r, hv r⟩ := by
    funext ξ
    have := p.rowMap_seed (μ := μ) m ((p.denote p.zeroVec μ).row s ξ)
    simp only [Prog.rowMap] at this
    rw [this, Prog.seedAt]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [Prog.coord_zG_vec hU (by
      simp only [Prog.vectors]
      omega) (p.zeroVec_ge (by omega)) (hv r)]
  rw [key]
  exact lead_sum (fun r : Fin μ.dOut => (⟨p.vecs.length + r, hv r⟩ : Fin s))
    (fun r r' e => Fin.ext (by simpa using congrArg Fin.val e)) _ r0 hr0

/-- The seed's row at a stage after the readout moments leads in a readout row's coordinate. -/
theorem Prog.seed_lead (h : p.Env μ) {s a : ℕ} (hs : p.vectors μ + p.forward + μ.dOut ≤ s) (m : Fin a → ℝ)
    (hm : ∀ r : Fin μ.dOut, coord m (p.yStage μ.dOut r) = 0) :
    ∃ t : Fin s, Lead t fun ξ =>
      (p.lower μ.dOut .seed).eval μ (coord ((p.denote p.zeroVec μ).row s ξ)) (coord m) 0 := by
  apply Prog.seed_lead_at h.unshared hs m
  have h0 : (fun r' : Fin μ.dOut => μ.κ p.scale * coord m (p.yStage μ.dOut r')) = fun _ => 0 := by
    funext r'
    rw [hm r', mul_zero]
  rw [h0]
  exact h.gradient

theorem Lead.const_mul {a : ℕ} {t : Fin a} {f : (Fin a → ℝ) → ℝ} (h : Lead t f) {c : ℝ} (hc : c ≠ 0) :
    Lead t fun ξ => c * f ξ :=
  ⟨(PB.const c).mul h.1, fun ξ => by
    obtain ⟨α, β, hα, hf⟩ := h.2 ξ
    exact ⟨c * α, c * β, mul_ne_zero hc hα, fun x => by
      show c * f _ = _
      rw [hf]
      ring⟩⟩

/-- For an init cotangent only the loss gradient at the actual frozen
    moments must be nonzero. No assumption on how those moments rescale. -/
structure Prog.Frozen (p : Prog) (μ : Model) : Prop where
  unshared : p.unshared = true
  gaussFwd : p.atInit.gaussFwd = true
  kappa : ∀ q < p.params.length, μ.κ q ≠ 0
  loss : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q
  noKink : p.NoKink μ
  seed : ∀ s, p.vectors μ + p.forward + μ.dOut ≤ s → ∃ t : Fin s, Lead t fun ξ =>
    (p.lower μ.dOut .seed).eval μ (coord ((p.denote p.zeroVec μ).row s ξ))
      (coord fun c : Fin s => pg ((p.denote p.zeroVec μ).star s) 4 c c) 0

theorem Prog.Env.frozen (h : p.Env μ) : p.Frozen μ :=
  ⟨h.unshared, h.gaussFwd, h.kappa, h.loss, h.noKink, fun _ hs => Prog.seed_lead h hs _ (Prog.coord_mom_y h hs)⟩

/-- At fixed moments an affine leading coordinate can reach the open
    interval of nonzero derivative. Its slope need not be independent of
    the other coordinates, nor does the cotangent need to be independent. -/
theorem Support.Holds.gate_pos {a : ℕ} {rank : Fin a → ℕ} {x : (Fin a → ℝ) → ℝ} {s : Support}
    (h : s.Holds rank x) (hs : s.leading = true) (k : Kernel)
    {t : Fin a} {dy : (Fin a → ℝ) → ℝ} (hd : Lead t dy) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * k.vjp (dy ξ) (x ξ)) * (c * k.vjp (dy ξ) (x ξ)) ∂(stdPi a) := by
  cases s <;> try cases hs
  obtain ⟨hb, hx, -, j, -, hj⟩ := h (by simp)
  obtain ⟨α, β, ha, he⟩ := hj 0
  obtain ⟨U, hU, h1, hne⟩ := Kernel.gate_open k
  have heq : x (Function.update 0 j ((1 - β) / α)) = 1 := by
    rw [he, mul_div_cancel₀ _ ha]
    ring
  have := isOpenPosMeasure_stdPi a
  have hpos := (hU.preimage hx).measure_pos (stdPi a)
    ⟨Function.update 0 j ((1 - β) / α), by simpa [heq] using h1⟩
  simp_rw [Kernel.vjp_mul k (dy _)]
  exact integral_sq_lead_mul_pos t hd.1 (pb_vjp_one hb k) hd.2
    (lt_of_lt_of_le hpos (measure_mono fun _ h => hne _ h)) hc

/-- A seed or an earlier marked backward G-var, read at a later stage's row, leads in some coordinate. -/
theorem Prog.base_lead (h : p.Frozen μ) {s : ℕ} (hs : p.vectors μ + p.forward + μ.dOut ≤ s) (hsK : s ≤ (p.denote p.zeroVec μ).K)
    {ok : ℕ → Bool}
    (hok : ∀ j, ok j = true → p.gStage μ.dOut j < s ∧ 0 < (p.denote p.zeroVec μ).pivotStar (p.gStage μ.dOut j)) {e : Expr}
    (he : e.cotBase p.params.length ok = true) :
    ∃ t : Fin s, Lead t fun ξ => (p.lower μ.dOut e).eval μ (coord ((p.denote p.zeroVec μ).row s ξ))
      (coord fun c : Fin s => pg ((p.denote p.zeroVec μ).star s) 4 c c) 0 := by
  cases e with
  | mul a b =>
    cases a with
    | c q =>
      cases b with
      | seed =>
        obtain ⟨t, ht⟩ := h.seed s hs
        simp only [Expr.cotBase, decide_eq_true_eq] at he
        refine ⟨t, ?_⟩
        simpa only [Prog.lower, Term.eval] using Lead.const_mul ht (h.kappa q he)
      | _ => simp [Expr.cotBase] at he
    | _ => simp [Expr.cotBase] at he
  | g j =>
    obtain ⟨hj, hpos⟩ := hok j he
    refine ⟨⟨_, hj⟩, ?_⟩
    have := zG_lead (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ (p.denote p.zeroVec μ).ψ
      (K := (p.denote p.zeroVec μ).K) (Tape.phiPB h.loss) hsK ⟨p.gStage μ.dOut j, hj⟩
      (by rw [Spec.pg_diag _ hj]; exact hpos.ne')
    simpa [Prog.lower, Term.eval, coord, hj] using this
  | _ => simp [Expr.cotBase] at he

/-- A backward instruction's input, scaled by a nonzero constant, has a positive second moment at a later stage's row. -/
theorem Prog.cot_pos (h : p.Frozen μ) {s : ℕ} (hs : p.vectors μ + p.forward + μ.dOut ≤ s) (hsK : s ≤ (p.denote p.zeroVec μ).K)
    {ok : ℕ → Bool}
    (hok : ∀ j, ok j = true → p.gStage μ.dOut j < s ∧ 0 < (p.denote p.zeroVec μ).pivotStar (p.gStage μ.dOut j)) {e : Expr}
    (he : CotScan.valid p.atInit p.plain ok e = true) (h0 : e.ZFree p.zeroVec) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * (p.lower μ.dOut e).eval μ (coord ((p.denote p.zeroVec μ).row s ξ))
        (coord fun c : Fin s => pg ((p.denote p.zeroVec μ).star s) 4 c c) 0) *
      (c * (p.lower μ.dOut e).eval μ (coord ((p.denote p.zeroVec μ).row s ξ))
        (coord fun c : Fin s => pg ((p.denote p.zeroVec μ).star s) 4 c c) 0) ∂(stdPi s) := by
  cases e with
  | vjp k dy x =>
    simp only [CotScan.valid, CotScan.argument, CotScan.check, CotScan.gate, Bool.and_eq_true] at he
    simp only [Expr.ZFree] at h0
    obtain ⟨t, ht⟩ := Prog.base_lead h hs hsK hok he.1
    have hba : ∀ j < p.forward, p.gStage μ.dOut j < s := fun j hj => by
      simp only [Prog.gStage, if_pos hj, Prog.vectors] at hs ⊢
      omega
    by_cases hp : p.plain = true
    · have hgauss : x.gauss p.params.length p.vecs.length p.forward = true := by simpa [hp] using he.2
      obtain ⟨w, hw, hev⟩ := Prog.lin (a := s) ((Prog.unshared_wf h.unshared).good hp) h.kappa le_rfl hba
        (by simp only [Prog.vectors] at hs; omega)
        (Prog.pivot_pos h.unshared h.gaussFwd h.kappa) (fun ξ c => coord ((p.denote p.zeroVec μ).row s ξ) c)
        (fun ξ c hc hg => p.denote_own h.unshared hc hg ξ) hgauss h0.2
      have := Lead.vjp_pos ht k hw hc
      simpa only [Prog.lower, Term.eval, hev] using this
    · have lead : (p.atInit.support p.forward x).leading = true := by simpa [hp] using he.2
      have holds := Prog.support_sound h.kappa le_rfl hba (by simp only [Prog.vectors] at hs; omega)
        (Prog.pivot_pos h.unshared h.gaussFwd h.kappa) (fun ξ => coord ((p.denote p.zeroVec μ).row s ξ))
        (fun ξ _ hc hg => p.denote_own h.unshared hc hg ξ)
        (coord fun c : Fin s => pg ((p.denote p.zeroVec μ).star s) 4 c c) 0 x
      exact holds.gate_pos lead k ht hc
  | _ =>
    obtain ⟨t, ht⟩ := Prog.base_lead h hs hsK hok (e := _) (by simpa [CotScan.valid, CotScan.check] using he)
    exact Lead.sq_pos ht hc

/-- **A marked backward G-var's pivot is positive**: the first use of its matrix in its direction divides by the
    second moment of its input, which the lead of its cotangent keeps positive. -/
theorem Prog.Frozen.pivot (h : p.Frozen μ) : ∀ j, p.atInit.cotOk p.plain j = true →
    p.forward ≤ j ∧ ∃ _ : j < p.instrs.length, 0 < (p.denote p.zeroVec μ).pivotStar (p.gStage μ.dOut j) := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj
  rcases hi : p.instrs[j]? with _ | i
  · have hn : (p.atInit.cotTable p.plain).size ≤ j := by
      simpa [Prog.cotTable, Prog.scan, scan_size, Prog.atInit] using List.getElem?_eq_none_iff.mp hi
    simp [Prog.cotOk, Array.getElem?_eq_none hn] at hj
  rw [Prog.cotOk_eq _ (p.atInit_instr hi), Bool.and_eq_true] at hj
  obtain ⟨hd, hcot⟩ := hj
  obtain ⟨hfw, hsc, hm⟩ : p.forward ≤ j ∧ i.scale < p.params.length ∧ i.mom = false := of_decide_eq_true hd
  obtain ⟨hjl, rfl⟩ := List.getElem?_eq_some_iff.mp hi
  refine ⟨hfw, hjl, ?_⟩
  have hv : p.vectors μ = p.vecs.length + μ.dOut := rfl
  have hgs : p.gStage μ.dOut j = p.vectors μ + μ.dOut + j := by
    simp only [Prog.gStage, hv, if_neg (not_lt.2 hfw)]
  have hfl := Prog.unshared_forward h.unshared
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length (z := p.zeroVec) μ.dOut hfl
  have hs : p.vectors μ + p.forward + μ.dOut ≤ p.gStage μ.dOut j := by omega
  have hsK : p.gStage μ.dOut j ≤ (p.denote p.zeroVec μ).K := by omega
  have hok : ∀ j', (if j' < j then p.atInit.cotOk p.plain j' else false) = true →
      p.gStage μ.dOut j' < p.gStage μ.dOut j ∧ 0 < (p.denote p.zeroVec μ).pivotStar (p.gStage μ.dOut j') := by
    intro j' hj'
    by_cases hlt : j' < j
    · rw [if_pos hlt] at hj'
      obtain ⟨hf', -, hp'⟩ := ih j' hlt hj'
      refine ⟨?_, hp'⟩
      simp only [Prog.gStage, hv, if_neg (not_lt.2 hf')] at hgs ⊢
      simp only [Prog.gStage, if_neg (not_lt.2 hfw)]
      omega
    · rw [if_neg hlt] at hj'
      exact absurd hj' (by simp)
  have hst := p.stage_gvar (z := p.zeroVec) μ hfl hi hm
  obtain ⟨hσ, hφ, -⟩ := Prog.denote_gvar (μ := μ) hst
  have hcls := Prog.bwd_first (μ := μ) h.unshared hfw hjl hm
  have hpiv : (p.denote p.zeroVec μ).pivotStar (p.gStage μ.dOut j) = √(gramG (p.denote p.zeroVec μ).mat (p.denote p.zeroVec μ).tr
      (p.denote p.zeroVec μ).σ (p.denote p.zeroVec μ).φ (p.gStage μ.dOut j) ((p.denote p.zeroVec μ).star (p.gStage μ.dOut j))
      (p.gStage μ.dOut j) (p.gStage μ.dOut j)) := cholRec_first _ _ hcls
  rw [hpiv]
  refine Real.sqrt_pos.2 ?_
  refine lt_of_lt_of_eq (Prog.cot_pos h hs hsK hok hcot (Expr.zfree_init _ _) (h.kappa _ hsc)) ?_
  unfold gramG
  refine integral_congr_ae (ae_of_all _ fun ξ => ?_)
  dsimp only
  rw [Prog.lower_init (u := coord ((p.denote p.zeroVec μ).row _ ξ)) μ μ.dOut (fun i hi => Prog.row_zero h.unshared hi ξ)]
  simp only [inpM, le_refl, ↓reduceDIte, hσ, hφ]
  rfl

theorem Prog.bwd_pivot (h : p.Env μ) : ∀ j, p.atInit.bwdOk j = true →
    p.forward ≤ j ∧ ∃ _ : j < p.instrs.length, 0 < (p.denote p.zeroVec μ).pivotStar (p.gStage μ.dOut j) := by
  simpa only [h.good.plain, Prog.cotOk_plain] using h.frozen.pivot

theorem Prog.bwdHom_ok {j : ℕ} (h : p.bwdHom j = true) : p.bwdOk j = true := by
  unfold Prog.bwdHom at h
  rcases hi : p.instrs[j]? with _ | i
  · simp [hi] at h
  · simp only [hi, Bool.and_eq_true] at h
    exact h.1.1.1

/-- A marked op's input tensor and the row its backward call returns. -/
theorem Prog.bwdMarked_row {g : Cert.GOp} (h : p.bwdMarked g = true) :
    p.homog p.forward = true ∧ p.readout.homog p.forward = true ∧ ∃ t r, g.ins = [t] ∧
      p.rows.find? (fun r => r.tensor == t && r.backward) = some r ∧
      ((∃ j, r.expr = .g j ∧ p.bwdHom j = true) ∨ ∃ k, r.expr = .mul (.c k) .seed ∧ k < p.params.length) := by
  simp only [Prog.bwdMarked, Prog.backwardReader_eq, Prog.bwdCheck, bwdWith, Prog.bwdGauge, Prog.findRow_true] at h
  rw [Bool.and_eq_true, Bool.and_eq_true] at h
  obtain ⟨⟨hh, hro⟩, h⟩ := h
  refine ⟨hh, hro, ?_⟩
  rcases hins : g.ins with _ | ⟨t, _ | ⟨t', ts⟩⟩ <;> rcases hpar : g.param with _ | q <;> simp [hins, hpar] at h
  rcases hfind : p.rows.find? (fun r => r.tensor == t && r.backward) with _ | r
  · simp [hfind] at h
  rw [hfind] at h
  obtain ⟨tn, bw, ex⟩ := r
  rcases ex with j | i | q | ⟨k, e⟩ | ⟨k, dy, x⟩ | ⟨a, b⟩ | ⟨a, b⟩ | _
  · refine ⟨t, ⟨tn, bw, .g j⟩, rfl, hfind, Or.inl ⟨j, rfl, ?_⟩⟩
    simp only [Bool.and_eq_true] at h
    exact h.1
  all_goals try (simp at h; done)
  rcases a with _ | _ | q | _ <;> rcases b with _ | _ | _ | _ | _ | _ | _ | _ <;> simp at h
  refine ⟨t, ⟨tn, bw, .mul (.c q) .seed⟩, rfl, hfind, Or.inr ⟨q, rfl, ?_⟩⟩
  exact h.1

/-- The compiled op `g`'s input tensor and its backward-call row, if the backward pass marks the op. -/
theorem bwdLimitOps_row {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .backward)[i]? = some true) :
    p.unshared = true ∧ p.atInit.kinkFree = true ∧ p.plain = true ∧ p.atInit.homog p.forward = true ∧
      p.atInit.readout.homog p.forward = true ∧ ∃ g t r, c.ops[i]? = some g ∧ g.ins = [t] ∧
      p.rows.find? (fun r => r.tensor == t && r.backward) = some r ∧
      ((∃ j, r.expr.init p.zeroVec = .g j ∧ p.atInit.bwdHom j = true) ∨
        ∃ k, r.expr.init p.zeroVec = .mul (.c k) .seed ∧ k < p.params.length) := by
  obtain ⟨hU, hK, g, hg, hm, -⟩ := limitOps_marked hc hi
  simp only [Prog.marked, Prog.markedTable, Bool.and_eq_true] at hm
  obtain ⟨hp, hm⟩ := hm
  obtain ⟨hh, hro, t, r', hins, hfind, hr⟩ := Prog.bwdMarked_row hm
  obtain ⟨r, hfind, he⟩ := p.atInit_find (fun _ => rfl) hfind
  rw [he] at hr
  exact ⟨hU, hK, hp, hh, hro, g, t, r, hg, hins, hfind, by simpa using hr⟩

/-- The compiled value of a tensor's gradient is its row's map, at the first gradient row for it. -/
theorem Prog.val_backward {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (t : String) (x : Fin n) {r : Row}
    (h : p.rows.find? (fun r => r.tensor == t && r.backward) = some r) :
    p.val p.zeroVec μ W t true x = p.ev p.zeroVec μ W r.expr x := by
  have e : (fun r : Row => r.tensor == t && r.backward == true) = fun r => r.tensor == t && r.backward := by
    funext r
    simp
  unfold Prog.val
  rw [e, h]
  rfl

/-- `e` is a `homRow` at init: a backward input over `bwdHom` G-vars on a positively homogeneous chain. -/
theorem Prog.homRow_iff {e : Expr} : p.atInit.homRow e = true ↔
    e.cot p.params.length p.vecs.length p.forward p.atInit.bwdHom = true ∧ e.cotHom p.forward = true ∧
      e.cotDeps p.atInit.bwdHom = true := by
  unfold Prog.homRow
  simp only [Bool.and_eq_true, and_assoc]
  exact Iff.rfl

/-- A marked op's backward-call row is a `homRow`. -/
theorem Prog.homRow_marked {e : Expr} (h : (∃ j, e = .g j ∧ p.atInit.bwdHom j = true) ∨
    ∃ k, e = .mul (.c k) .seed ∧ k < p.params.length) : p.atInit.homRow e = true := by
  refine Prog.homRow_iff.2 ?_
  rcases h with ⟨j, rfl, hj⟩ | ⟨k, rfl, hk⟩
  · simp [Expr.cot, Expr.cotBase, Expr.cotHom, Expr.cotDeps, hj]
  · simp [Expr.cot, Expr.cotBase, Expr.cotHom, Expr.cotDeps, hk]

/-- Tensor `t`'s first gradient row `r` is read through the master theorem: the program is in the unshared, kink-free
    class with a positively homogeneous forward pass and readout, and `r` at init is a `homRow`. -/
structure Prog.HomGrad (p : Prog) (t : String) (r : Row) : Prop where
  unshared : p.unshared = true
  kinkFree : p.atInit.kinkFree = true
  plain : p.plain = true
  homog : p.atInit.homog p.forward = true
  readout : p.atInit.readout.homog p.forward = true
  find : p.rows.find? (fun r => r.tensor == t && r.backward) = some r
  row : p.atInit.homRow (r.expr.init p.zeroVec) = true

/-- A marked op's input has a `HomGrad` gradient row. -/
theorem bwdLimitOps_homGrad {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .backward)[i]? = some true) : ∃ g t r, c.ops[i]? = some g ∧ g.ins = [t] ∧ p.HomGrad t r := by
  obtain ⟨hU, hK, hp, hh, hro, g, t, r, hg, hins, hfind, hrow⟩ := bwdLimitOps_row hc hi
  exact ⟨g, t, r, hg, hins, hU, hK, hp, hh, hro, hfind, Prog.homRow_marked hrow⟩

/-- The plain init support argument needs no exact rescaling of the logits. -/
theorem Prog.env_of_plain {c : Cert} (hc : compile c = .ok p) (hU : p.unshared = true)
    (hK : p.atInit.kinkFree = true) (hp : p.plain = true)
    (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hℓ0 : ∃ r, μ.loss (fun _ => 0) r ≠ 0)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) : p.Env μ :=
  have h := Prog.kinkFree_iff.1 hK
  ⟨hU, h.1, Expr.vjpFree_init h.2.1, compile_good hc hp, hκ, hℓ, Prog.noKink hU hK hκ, hℓ0⟩

/-- `HomGrad`'s program, a continuous loss gradient nonzero at the zero readout and nonzero base constants give
    `Prog.Env`. -/
theorem Prog.HomGrad.env {c : Cert} {t : String} {r : Row} (hc : compile c = .ok p) (h : p.HomGrad t r)
    (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hℓ0 : ∃ r, μ.loss (fun _ => 0) r ≠ 0)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) : p.Env μ :=
  Prog.env_of_plain hc h.unshared h.kinkFree h.plain hℓ hℓ0 hκ

/-- At init a seed or positive-pivot transpose, optionally gated at
    a live leading coordinate, has positive limit mean square. -/
theorem Prog.Frozen.cot_cv (env : p.Frozen μ) {t : String} {r : Row}
    (hf : p.rows.find? (fun r => r.tensor == t && r.backward) = some r)
    (hrow : CotScan.valid p.atInit p.plain (p.atInit.cotOk p.plain) (r.expr.init p.zeroVec) = true)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec μ W t true x ^ 2) / n) L := by
  have hr : r ∈ p.rows := List.mem_of_find?_eq_some hf
  have conv := Prog.rows_converge hI env.loss env.noKink (Prog.pivots env.unshared env.gaussFwd env.kappa hI) hr hr
  refine ⟨_, ?pos, CvI.congr (fun n W => ?cv) conv⟩
  case cv =>
    simp only [Prog.val_backward W t _ hf, sq]
    rfl
  case pos =>
    have hw := Prog.unshared_wf env.unshared
    have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut :=
      p.tape_length (z := p.zeroVec) μ.dOut hw.fwd
    have hF := hw.fwd
    have hs : p.vectors μ + p.forward + μ.dOut ≤ (p.denote p.zeroVec μ).K := by
      simp only [Prog.vectors]
      omega
    have hok : ∀ j, p.atInit.cotOk p.plain j = true → p.gStage μ.dOut j < (p.denote p.zeroVec μ).K ∧
        0 < (p.denote p.zeroVec μ).pivotStar (p.gStage μ.dOut j) := fun j hj => by
      obtain ⟨hfw, hjl, hpos⟩ := env.pivot j hj
      refine ⟨?_, hpos⟩
      simp only [Prog.gStage, not_lt.2 hfw, ite_false]
      omega
    have hpos := Prog.cot_pos env hs le_rfl hok hrow (Expr.zfree_init _ _) one_ne_zero
    refine lt_of_lt_of_eq hpos (integral_congr_ae (ae_of_all _ fun ξ => ?_))
    have hB : (p.lower μ.dOut (r.expr.init p.zeroVec)).Below μ.dOut 1 (p.denote p.zeroVec μ).K :=
      Prog.lower_below p μ (fun j hj => by
          simp only [Prog.gStage]
          split_ifs <;> omega) (by omega) (fun _ => hs) _ ((hw.rows r hr).init p.zeroVec)
    have hm := Term.eval_congr (μ := μ) (a := (p.denote p.zeroVec μ).K)
      (m := coord fun c : Fin (p.denote p.zeroVec μ).K =>
        pg ((p.denote p.zeroVec μ).star (p.denote p.zeroVec μ).K) 4 c c)
      (m' := coord fun b : Fin ((p.denote p.zeroVec μ).K + 1) => (p.denote p.zeroVec μ).mstar b) (fun j hj => by
        simp only [coord, hj, hj.trans (Nat.lt_succ_self _), dite_true]
        exact pg_star4_eq _ _ _ _ _ hj) _ (u := coord ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ))
      (u' := coord ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K ξ)) (fun _ _ => rfl) hB 0 Nat.zero_lt_one
    simp only [one_mul]
    rw [← p.rowMap_init μ (fun i hi => Prog.row_zero env.unshared hi ξ) r.expr]
    exact congrArg₂ (· * ·) hm hm

/-- **A `HomGrad` gradient row, at any continuous loss gradient nonzero at the zero readout**: for nonzero base
    constants its compiled value has a mean square converging, at any rate ideal, to a positive limit (the master
    theorem's, `Prog.rows_converge`; positive by `Prog.cot_pos`). `Proofs/Core/NetsorSeed.lean` reads it at each fixed
    unit seed. -/
theorem Prog.HomGrad.cv {c : Cert} {t : String} {r : Row} (hc : compile c = .ok p) (h : p.HomGrad t r) (μ : Model)
    (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q) (hℓ0 : ∃ r, μ.loss (fun _ => 0) r ≠ 0)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec μ W t true x ^ 2) / n) L := by
  apply (h.env hc hℓ hℓ0 hκ).frozen.cot_cv h.find _ hI
  rw [h.plain, Prog.cotOk_plain, CotScan.valid_plain]
  have hcot := (Prog.homRow_iff.1 h.row).1
  rw [← Expr.cot_deps _ _ _ p.atInit.bwdOk _ _ (fun _ => Prog.bwdHom_ok)] at hcot
  exact (Bool.and_eq_true_iff.mp hcot).1

/-- **A backward-call row at a marked op, at the proved loss laws**: `Prog.HomGrad.cv` at the op's input, for a
    model whose loss is the certificate's proved law (`Model.Proved`). -/
theorem bwdLimitOps_sound {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .backward)[i]? = some true) (μ : Model) (hμ : μ.Proved c)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ g t, c.ops[i]? = some g ∧ g.ins = [t] ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val p.zeroVec μ W t true x ^ 2) / n) L := by
  obtain ⟨hℓ, hne⟩ := Model.Proved.loss hc hμ
  obtain ⟨g, t, r, hg, hins, h⟩ := bwdLimitOps_homGrad hc hi
  exact ⟨g, t, hg, hins, h.cv hc μ hℓ (hne _) hκ hI⟩

end TensorEngine.Core.Netsor
