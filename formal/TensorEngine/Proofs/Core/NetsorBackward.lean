/- The master theorem at an op's init backward-call row (`Core/NetsorBackward.lean`'s `bwdLimitOps`). -/
import TensorEngine.Proofs.Core.NetsorReadout
import TensorEngine.Proofs.Core.NetsorTrainGauge

open MeasureTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.NonSmooth
  TensorEngine.Programs.GenX.ParamControlled TensorEngine.Rate TensorEngine.Core.Cert

variable {p : Prog} {μ : Model}

/-- A backward G-var is the first use of its matrix in its direction: no earlier stage shares its class. -/
theorem Prog.bwd_first (hU : p.unshared = true) (hG : p.Good) {j : ℕ} (hj : p.forward ≤ j) (hjl : j < p.instrs.length) :
    ∀ t < p.gStage μ.dOut j, cls (p.denote μ).mat (p.denote μ).tr t ≠
      cls (p.denote μ).mat (p.denote μ).tr (p.gStage μ.dOut j) := by
  intro t ht hcl
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hcl
  have hgs : p.gStage μ.dOut j = p.vectors μ + μ.dOut + j := by
    simp only [Prog.gStage, Prog.vectors, if_neg (not_lt.2 hj)]
  have hv : p.vectors μ = p.vecs.length + μ.dOut := rfl
  have hfl := Prog.unshared_forward hU
  have hKl : (p.denote μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length μ.dOut hfl
  obtain ⟨hl, hst, hmat⟩ := Prog.bwd_stage (μ := μ) hU (a := p.gStage μ.dOut j)
    (by simp only [hgs, Prog.vectors]; omega) (by rw [hKl, hgs]; simp only [Prog.vectors]; omega)
  have hj' : p.gStage μ.dOut j - p.vectors μ - μ.dOut = j := by
    rw [hgs]
    omega
  simp only [hj'] at hl hst hmat
  obtain ⟨m0, sc0, e0, hi0, hm0, -⟩ := hG.instr j hjl
  have hins : p.instrs[j] = Instr.mk m0 true sc0 e0 := by
    have := List.getElem?_eq_getElem hjl
    rw [hi0] at this
    simpa [decide_eq_true hj] using this.symm
  have htrs : (p.denote μ).tr (p.gStage μ.dOut j) = true := by
    simp only [Prog.denote, Tape.denote, hst, hins]
  have hlt : p.instrs[j].mat < p.mats.length := Prog.unshared_mat hU j hjl
  by_cases htv : t < p.vectors μ
  · have := (Prog.vec_stage (μ := μ) htv).2.2
    rw [hm] at this
    omega
  by_cases htf : t < p.vectors μ + p.forward
  · obtain ⟨k, rfl⟩ : ∃ k, t = p.vectors μ + k := ⟨t - p.vectors μ, by omega⟩
    obtain ⟨hl', hst', -⟩ := Prog.fwd_stage (μ := μ) hU (show k < p.forward by omega)
    obtain ⟨m1, sc1, e1, hi1, -, -⟩ := hG.instr k hl'
    have hins1 : p.instrs[k] = Instr.mk m1 false sc1 e1 := by
      have := List.getElem?_eq_getElem hl'
      rw [hi1] at this
      simpa [show ¬ p.forward ≤ k by omega] using this.symm
    have : (p.denote μ).tr (p.vectors μ + k) = false := by
      simp only [Prog.denote, Tape.denote, hst', hins1]
    rw [this, htrs] at htr
    exact Bool.false_ne_true htr
  by_cases htm : t < p.vectors μ + p.forward + μ.dOut
  · have hmom := Prog.mom_stage_eq (μ := μ) hfl (a := t) (by omega) htm
    have : ((p.denote μ).mat t : ℕ) = p.mats.length + p.vectors μ := by
      simp only [Prog.denote, Tape.denote, hmom, Option.map_some, Option.getD_some, Stage.mat]
      exact Nat.mod_eq_of_lt (by
        have hm : p.matrices μ = p.mats.length + (p.vecs.length + μ.dOut) + 1 := rfl
        show p.mats.length + p.vectors μ < p.matrices μ
        omega)
    have h' := congrArg Fin.val hm
    rw [this, hmat] at h'
    omega
  · obtain ⟨hl', -, hmat'⟩ := Prog.bwd_stage (μ := μ) hU (a := t) (by omega) (by omega)
    have h' := congrArg Fin.val hm
    rw [hmat', hmat] at h'
    have := Prog.unshared_sep hU hl' hl (by omega) h'
    omega

/-- What the backward limit route reads: an unshared, Gaussian-forward compiled program with nonzero base constants,
    a continuous loss gradient that is nonzero at the zero readout, and no kinks in the limit. -/
structure Prog.Env (p : Prog) (μ : Model) : Prop where
  unshared : p.unshared = true
  gaussFwd : p.gaussFwd = true
  vjpFree : p.readout.vjpFree = true
  good : p.Good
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
theorem Prog.pg_diag {a s : ℕ} (hs : s < a) :
    pg ((p.denote μ).star a) 0 s s = (p.denote μ).pivotStar s := by
  rw [pg_thetaStarGM_stage _ _ _ _ _ (Nat.succ_le_of_lt hs) 0 (Nat.lt_succ_self s) (Nat.lt_succ_self s)]
  show pg (growP (thetaStarG _ _ _ _ _ _ s) _) 0 s s = _
  rw [pg_growP_new _ _ 0 (Nat.lt_succ_self s)]
  rfl

/-- The limit moments a stage reads at its readout coordinates are zero. -/
theorem Prog.coord_mom_y (h : p.Env μ) {s : ℕ} (hs : p.vectors μ + p.forward + μ.dOut ≤ s) (r : Fin μ.dOut) :
    coord (fun c : Fin s => pg ((p.denote μ).star s) 4 c c) (p.yStage μ.dOut r) = 0 := by
  have hy : p.yStage μ.dOut r < s := by
    simp only [Prog.yStage, Prog.vectors] at hs ⊢
    omega
  simp only [coord, hy, dite_true]
  rw [pg_star4_eq _ _ _ _ _ hy]
  exact Prog.mstar_y h.unshared h.good.readout h.vjpFree r.2

/-- The seed's row at a stage after the readout moments leads in a readout row's coordinate. -/
theorem Prog.seed_lead (h : p.Env μ) {s a : ℕ} (hs : p.vectors μ + p.forward + μ.dOut ≤ s) (m : Fin a → ℝ)
    (hm : ∀ r : Fin μ.dOut, coord m (p.yStage μ.dOut r) = 0) :
    ∃ t : Fin s, Lead t fun ξ => (p.lower μ.dOut .seed).eval μ (coord ((p.denote μ).row s ξ)) (coord m) 0 := by
  obtain ⟨r0, hr0⟩ := h.gradient
  have hv : ∀ r : Fin μ.dOut, p.vecs.length + r < s := fun r => by
    simp only [Prog.vectors] at hs
    omega
  refine ⟨⟨p.vecs.length + r0, hv r0⟩, ?_⟩
  have key : (fun ξ : Fin s → ℝ => (p.lower μ.dOut .seed).eval μ (coord ((p.denote μ).row s ξ)) (coord m) 0) =
      fun ξ => ∑ r : Fin μ.dOut, μ.loss (fun _ => 0) r * ξ ⟨p.vecs.length + r, hv r⟩ := by
    funext ξ
    have := p.rowMap_seed (μ := μ) m ((p.denote μ).row s ξ)
    simp only [Prog.rowMap] at this
    rw [this, Prog.seedAt]
    refine Finset.sum_congr rfl fun r _ => ?_
    have h0 : (fun r' : Fin μ.dOut => μ.κ p.scale * coord m (p.yStage μ.dOut r')) = fun _ => 0 := by
      funext r'
      rw [hm r', mul_zero]
    rw [h0, Prog.coord_zG_vec h.unshared (by simp only [Prog.vectors]; omega) (hv r)]
  rw [key]
  exact lead_sum (fun r : Fin μ.dOut => (⟨p.vecs.length + r, hv r⟩ : Fin s))
    (fun r r' e => Fin.ext (by simpa using congrArg Fin.val e)) _ r0 hr0

theorem Lead.const_mul {a : ℕ} {t : Fin a} {f : (Fin a → ℝ) → ℝ} (h : Lead t f) {c : ℝ} (hc : c ≠ 0) :
    Lead t fun ξ => c * f ξ :=
  ⟨(PB.const c).mul h.1, fun ξ => by
    obtain ⟨α, β, hα, hf⟩ := h.2 ξ
    exact ⟨c * α, c * β, mul_ne_zero hc hα, fun x => by
      show c * f _ = _
      rw [hf]
      ring⟩⟩

/-- A seed or an earlier marked backward G-var, read at a later stage's row, leads in some coordinate. -/
theorem Prog.base_lead (h : p.Env μ) {s : ℕ} (hs : p.vectors μ + p.forward + μ.dOut ≤ s) (hsK : s ≤ (p.denote μ).K)
    {ok : ℕ → Bool}
    (hok : ∀ j, ok j = true → p.gStage μ.dOut j < s ∧ 0 < (p.denote μ).pivotStar (p.gStage μ.dOut j)) {e : Expr}
    (he : e.cotBase p.params.length ok = true) :
    ∃ t : Fin s, Lead t fun ξ => (p.lower μ.dOut e).eval μ (coord ((p.denote μ).row s ξ))
      (coord fun c : Fin s => pg ((p.denote μ).star s) 4 c c) 0 := by
  cases e with
  | mul a b =>
    cases a with
    | c q =>
      cases b with
      | seed =>
        obtain ⟨t, ht⟩ := Prog.seed_lead h hs _ (Prog.coord_mom_y h hs)
        simp only [Expr.cotBase, decide_eq_true_eq] at he
        refine ⟨t, ?_⟩
        simpa only [Prog.lower, Term.eval] using Lead.const_mul ht (h.kappa q he)
      | _ => simp [Expr.cotBase] at he
    | _ => simp [Expr.cotBase] at he
  | g j =>
    obtain ⟨hj, hpos⟩ := hok j he
    refine ⟨⟨_, hj⟩, ?_⟩
    have := zG_lead _ _ _ _ _ (Prog.phiPB h.loss h.noKink) hsK ⟨p.gStage μ.dOut j, hj⟩
      (by rw [Prog.pg_diag hj]; exact hpos.ne')
    simpa [Prog.lower, Term.eval, coord, hj] using this
  | _ => simp [Expr.cotBase] at he

/-- A backward instruction's input, scaled by a nonzero constant, has a positive second moment at a later stage's row. -/
theorem Prog.cot_pos (h : p.Env μ) {s : ℕ} (hs : p.vectors μ + p.forward + μ.dOut ≤ s) (hsK : s ≤ (p.denote μ).K)
    {ok : ℕ → Bool}
    (hok : ∀ j, ok j = true → p.gStage μ.dOut j < s ∧ 0 < (p.denote μ).pivotStar (p.gStage μ.dOut j)) {e : Expr}
    (he : e.cot p.params.length p.vecs.length p.forward ok = true) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * (p.lower μ.dOut e).eval μ (coord ((p.denote μ).row s ξ))
        (coord fun c : Fin s => pg ((p.denote μ).star s) 4 c c) 0) *
      (c * (p.lower μ.dOut e).eval μ (coord ((p.denote μ).row s ξ))
        (coord fun c : Fin s => pg ((p.denote μ).star s) 4 c c) 0) ∂(stdPi s) := by
  cases e with
  | vjp k dy x =>
    simp only [Expr.cot, Bool.and_eq_true] at he
    obtain ⟨t, ht⟩ := Prog.base_lead h hs hsK hok he.1
    have hba : ∀ j < p.forward, p.gStage μ.dOut j < s := fun j hj => by
      simp only [Prog.gStage, if_pos hj, Prog.vectors] at hs ⊢
      omega
    obtain ⟨w, hw, hev⟩ := Prog.lin (a := s) h.unshared h.kappa le_rfl hba
      (by simp only [Prog.vectors] at hs; omega)
      (fun t ht => Prog.pivot_pos h.unshared h.gaussFwd h.kappa t ht) (e := x) (by simpa [Expr.gauss] using he.2)
    have := Lead.vjp_pos ht k hw hc
    simpa only [Prog.lower, Term.eval, hev] using this
  | _ =>
    obtain ⟨t, ht⟩ := Prog.base_lead h hs hsK hok (e := _) (by simpa [Expr.cot] using he)
    exact Lead.sq_pos ht hc

/-- **A marked backward G-var's pivot is positive**: the first use of its matrix in its direction divides by the
    second moment of its input, which the lead of its cotangent keeps positive. -/
theorem Prog.bwd_pivot (h : p.Env μ) : ∀ j, p.bwdOk j = true →
    p.forward ≤ j ∧ ∃ _ : j < p.instrs.length, 0 < (p.denote μ).pivotStar (p.gStage μ.dOut j) := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj
  unfold Prog.bwdOk at hj
  rcases hi : p.instrs[j]? with _ | i
  · simp [hi] at hj
  rw [hi] at hj
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hj
  obtain ⟨⟨hfw, hsc⟩, hcot⟩ := hj
  have hjl : j < p.instrs.length := (List.getElem?_eq_some_iff.1 hi).1
  obtain ⟨m0, sc0, e0, hi0, -⟩ := h.good.instr j hjl
  have hii : i = Instr.mk m0 (decide (p.forward ≤ j)) sc0 e0 := by
    rw [hi0] at hi
    exact (Option.some.inj hi).symm
  refine ⟨hfw, hjl, ?_⟩
  have hv : p.vectors μ = p.vecs.length + μ.dOut := rfl
  have hgs : p.gStage μ.dOut j = p.vectors μ + μ.dOut + j := by
    simp only [Prog.gStage, hv, if_neg (not_lt.2 hfw)]
  have hfl := Prog.unshared_forward h.unshared
  have hKl : (p.denote μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length μ.dOut hfl
  have hs : p.vectors μ + p.forward + μ.dOut ≤ p.gStage μ.dOut j := by omega
  have hsK : p.gStage μ.dOut j ≤ (p.denote μ).K := by omega
  have hok : ∀ j', (if j' < j then p.bwdOk j' else false) = true →
      p.gStage μ.dOut j' < p.gStage μ.dOut j ∧ 0 < (p.denote μ).pivotStar (p.gStage μ.dOut j') := by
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
  obtain ⟨hl, hst, -⟩ := Prog.bwd_stage (μ := μ) h.unshared (a := p.gStage μ.dOut j) hs (by omega)
  have hj' : p.gStage μ.dOut j - p.vectors μ - μ.dOut = j := by omega
  simp only [hj', hii] at hl hst
  obtain ⟨hσ, hφ, -⟩ := Prog.denote_gvar (μ := μ) hst
  have hcls := Prog.bwd_first (μ := μ) h.unshared h.good hfw hjl
  have hpiv : (p.denote μ).pivotStar (p.gStage μ.dOut j) = √(gramG (p.denote μ).mat (p.denote μ).tr
      (p.denote μ).σ (p.denote μ).φ (p.gStage μ.dOut j) ((p.denote μ).star (p.gStage μ.dOut j))
      (p.gStage μ.dOut j) (p.gStage μ.dOut j)) := cholRec_first _ _ hcls
  rw [hpiv]
  refine Real.sqrt_pos.2 ?_
  have hsc' : sc0 < p.params.length := by simpa [hii] using hsc
  have hcot' : e0.cot p.params.length p.vecs.length p.forward
      (fun j' => if j' < j then p.bwdOk j' else false) = true := by simpa [hii] using hcot
  refine lt_of_lt_of_eq (Prog.cot_pos h hs hsK hok hcot' (c := μ.κ sc0) (h.kappa sc0 hsc')) ?_
  unfold gramG
  refine integral_congr_ae (ae_of_all _ fun ξ => ?_)
  have hins : p.instrs[j] = Instr.mk m0 true sc0 e0 := by
    have := List.getElem?_eq_getElem hjl
    rw [hi0] at this
    simpa [decide_eq_true hfw] using this.symm
  simp only [inpM, le_refl, ↓reduceDIte, hσ, hφ, hins]
  rfl

/-- A marked op's input tensor and the row its backward call returns. -/
theorem Prog.bwdMarked_row {g : Cert.GOp} (h : p.bwdMarked g = true) :
    ∃ t r, g.ins = [t] ∧ p.rows.find? (fun r => r.tensor == t && r.backward) = some r ∧
      ((∃ j, r.expr = .g j ∧ p.bwdOk j = true) ∨ ∃ k, r.expr = .mul (.c k) .seed ∧ k < p.params.length) := by
  unfold Prog.bwdMarked at h
  rcases hins : g.ins with _ | ⟨t, _ | ⟨t', ts⟩⟩ <;> rcases hpar : g.param with _ | q <;> simp [hins, hpar] at h
  replace h := h.2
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
    p.unshared = true ∧ p.kinkFree = true ∧ ∃ g t r, c.ops[i]? = some g ∧ g.ins = [t] ∧
      p.rows.find? (fun r => r.tensor == t && r.backward) = some r ∧
      ((∃ j, r.expr = .g j ∧ p.bwdOk j = true) ∨ ∃ k, r.expr = .mul (.c k) .seed ∧ k < p.params.length) := by
  have hrow : (limitOps c .backward)[i]? = some true := hi
  simp only [limitOps, Prog.limitOps, hc] at hrow
  split_ifs at hrow with hup
  · simp only [Bool.and_eq_true] at hup
    refine ⟨hup.1, hup.2, ?_⟩
    simp only [List.getElem?_map, Option.map_eq_some_iff, Prog.marked] at hrow
    obtain ⟨g, hg, hm⟩ := hrow
    obtain ⟨t, r, hins, hfind, hr⟩ := Prog.bwdMarked_row hm
    exact ⟨g, t, r, hg, hins, hfind, hr⟩
  · simp [List.getElem?_replicate] at hrow

/-- The compiled value of a tensor's gradient is its row's map, at the first gradient row for it. -/
theorem Prog.val_backward {n : ℕ} (W : Idx (p.matrices μ) n → ℝ) (t : String) (x : Fin n) {r : Row}
    (h : p.rows.find? (fun r => r.tensor == t && r.backward) = some r) :
    p.val μ W t true x = p.ev μ W r.expr x := by
  have e : (fun r : Row => r.tensor == t && r.backward == true) = fun r => r.tensor == t && r.backward := by
    funext r
    simp
  unfold Prog.val
  rw [e, h]
  rfl

/-- A readout's zero-law bias leaves the compiled program's state unchanged (`forwardBias`): the readout's seed is the
    loss's own gradient at the bias output, so `bwdLimitOps_sound` covers a readout with such a bias. -/
theorem forwardBias_readout_zero (c : Cert) (g : GOp) (q t : String) (fout : Rat) (s : State) {r : ℕ} {x : String}
    (hr : s.readout = some (r, x)) (ho : (c.ops[r]?).any (·.out == t) = true)
    (hl : TensorEngine.Rules.Protocol.str g.fields "law" "-" = "zero") : forwardBias c g q t fout s = .ok ((), s) := by
  simp [forwardBias, hr, ho, hl, StateT.bind, StateT.get, StateT.pure, bind, pure, get, getThe, MonadStateOf.get, Except.pure, Except.bind]

/-- **A backward-call row at a marked op**: if the backward pass marks op `i` of a certificate that compiles to `p`,
    then for nonzero base constants, a continuous loss gradient and a loss gradient with a nonzero entry at the zero
    readout (`hℓ0`; `Model.CrossEntropy.hℓ0` and `Model.TracedValue.hℓ0` give it for the laws the engine shows attained),
    the compiled gradient the op returns to its input has a mean square converging, at any rate
    ideal, to a positive limit (the master theorem's, `Prog.rows_converge`). -/
theorem bwdLimitOps_sound {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .backward)[i]? = some true) (μ : Model) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) (hℓ0 : ∃ r, μ.loss (fun _ => 0) r ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) :
    ∃ g t, c.ops[i]? = some g ∧ g.ins = [t] ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W => (∑ x, p.val μ W t true x ^ 2) / n) L := by
  obtain ⟨hU, hK, g, t, r, hg, hins, hfind, hrow⟩ := bwdLimitOps_row hc hi
  have hK' := hK
  simp only [Prog.kinkFree, Bool.and_eq_true] at hK'
  have hG : p.gaussFwd = true := hK'.1.1.1
  have hnk := Prog.noKink (μ := μ) hU hK hκ
  have env : p.Env μ := ⟨hU, hG, hK'.1.1.2, compile_good c p hc, hκ, hℓ, hnk, hℓ0⟩
  have hr : r ∈ p.rows := List.mem_of_find?_eq_some hfind
  have conv := Prog.rows_converge hI hℓ hnk (Prog.pivots hU hG hκ hI) hr hr
  refine ⟨g, t, hg, hins, ?L, ?pos, ?cv⟩
  case cv =>
    have key : (fun (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) => (∑ x, p.val μ W t true x ^ 2) / n) =
        fun n W => (∑ x, p.rowMap μ r.expr (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).moment (p.denote μ).K b n W)
          ((p.denote μ).rows (p.denote μ).K n W x) *
          p.rowMap μ r.expr (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).moment (p.denote μ).K b n W)
          ((p.denote μ).rows (p.denote μ).K n W x)) / n := by
      funext n W
      simp only [Prog.val_backward W t _ hfind, sq]
      rfl
    rw [key]
    exact conv
  case pos =>
    have hfl := Prog.unshared_forward hU
    have hKl : (p.denote μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length μ.dOut hfl
    rcases hrow with ⟨j, hj, hok⟩ | ⟨k, hk, hkl⟩
    · obtain ⟨hfw, hjl, hpos⟩ := Prog.bwd_pivot env j hok
      have hv : p.vectors μ = p.vecs.length + μ.dOut := rfl
      have hgs : p.gStage μ.dOut j = p.vecs.length + μ.dOut + μ.dOut + j := by
        simp only [Prog.gStage, if_neg (not_lt.2 hfw)]
      have hjK : p.gStage μ.dOut j < (p.denote μ).K := by omega
      have hl := zG_lead _ _ _ _ _ (Prog.phiPB hℓ hnk) le_rfl ⟨p.gStage μ.dOut j, hjK⟩
        (by rw [Prog.pg_diag hjK]; exact hpos.ne')
      have := Lead.sq_pos (c := 1) hl one_ne_zero
      rw [hj]
      refine lt_of_lt_of_eq this (integral_congr_ae (ae_of_all _ fun ξ => ?_))
      simp only [Prog.rowMap, Prog.lower, Term.eval, one_mul, coord, hjK, dite_true]
    · have hs : p.vectors μ + p.forward + μ.dOut ≤ (p.denote μ).K := by
        simp only [Prog.vectors] at *
        omega
      obtain ⟨t', ht⟩ := Prog.seed_lead env hs (fun b : Fin ((p.denote μ).K + 1) => (p.denote μ).mstar b) (fun r => by
        have hy : p.yStage μ.dOut r < (p.denote μ).K + 1 := by
          simp only [Prog.yStage, Prog.vectors] at *
          omega
        simp only [coord, hy, dite_true]
        exact Prog.mstar_y hU env.good.readout env.vjpFree r.2)
      have := Lead.sq_pos ht (hκ k hkl)
      rw [hk]
      refine lt_of_lt_of_eq this (integral_congr_ae (ae_of_all _ fun ξ => ?_))
      simp only [Prog.rowMap, Prog.lower, Term.eval]

/-- **The abc orbit of a marked op's backward call**: at the rescaled model (base constants `κ' n q = κ q / τ n q`,
    learning rates `η' n q = τ n q ^ 2 η q`) and the draw scaled by each matrix's factor, SGD at step zero leaves the
    compiled gradient unchanged (`Prog.sgd_val`), so its mean square converges to the same positive limit as at `μ`. -/
theorem bwdLimitOps_abc {c : Cert} {p : Prog} (hc : compile c = .ok p) {i : ℕ}
    (hi : (limitOps c .backward)[i]? = some true) (μ : Model) (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q)
    (hκ : ∀ q < p.params.length, μ.κ q ≠ 0) (hℓ0 : ∃ r, μ.loss (fun _ => 0) r ≠ 0)
    {I : (ℕ → ℝ≥0∞) → Prop} {s : ℕ} (hI : RateIdeal I s) (κ' η' τ : ℕ → ℕ → ℝ)
    (hκ' : ∀ n q, κ' n q * τ n q = μ.κ q) (hη : ∀ n q, η' n q = τ n q ^ 2 * μ.η q) :
    ∃ g t, c.ops[i]? = some g ∧ g.ins = [t] ∧ ∃ L : ℝ, 0 < L ∧
      CvI I (matsLaw (p.matrices μ)) (fun n W =>
        (∑ x, p.val (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor (τ n)) W) t true x ^ 2) / n) L := by
  obtain ⟨g, t, hg, hins, L, hL, cv⟩ := bwdLimitOps_sound hc hi μ hℓ hκ hℓ0 hI
  refine ⟨g, t, hg, hins, L, hL, ?_⟩
  have key : (fun (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) =>
      (∑ x, p.val (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor (τ n)) W) t true x ^ 2) / n) =
        fun (n : ℕ) (W : Idx (p.matrices μ) n → ℝ) => (∑ x, p.val μ W t true x ^ 2) / n := by
    funext n W
    have h : ∀ x : Fin n, p.val (μ.rescale (κ' n) (η' n)) (scaleDraw (p.factor (τ n)) W) t true x =
        p.val μ W t true x := fun x => Prog.sgd_val hc (τ n) (hκ' n) (hη n) W 0 t true x
    simp only [h]
  rw [key]
  exact cv

/-- Cross-entropy against class `y`: the loss gradient is `softmax q - e_y`. -/
def Model.CrossEntropy (μ : Model) (y : Fin μ.dOut) : Prop :=
  ∀ q r, μ.loss q r = Real.exp (q r) / ∑ s, Real.exp (q s) - if r = y then 1 else 0

/-- A traced value: the loss gradient is one at every entry. -/
def Model.TracedValue (μ : Model) : Prop := ∀ q r, μ.loss q r = 1

theorem Model.CrossEntropy.continuous {μ : Model} {y : Fin μ.dOut} (h : μ.CrossEntropy y) :
    Continuous fun q : Fin μ.dOut → ℝ => μ.loss q := by
  have : (fun q : Fin μ.dOut → ℝ => μ.loss q) =
      fun q r => Real.exp (q r) / ∑ s, Real.exp (q s) - if r = y then 1 else 0 := by
    funext q r
    exact h q r
  rw [this]
  refine continuous_pi fun r => Continuous.sub (Continuous.div ?_ ?_ fun q => ?_) continuous_const
  · exact Real.continuous_exp.comp (continuous_apply r)
  · exact continuous_finsetSum _ fun s _ => Real.continuous_exp.comp (continuous_apply s)
  · exact (Finset.sum_pos (fun s _ => Real.exp_pos _) ⟨r, Finset.mem_univ r⟩).ne'

/-- Over at least two classes the cross-entropy gradient at the zero readout is `1 / C - e_y`: nonzero at any class
    other than the target. -/
theorem Model.CrossEntropy.hℓ0 {μ : Model} {y : Fin μ.dOut} (h : μ.CrossEntropy y) (hC : 2 ≤ μ.dOut) :
    ∃ r, μ.loss (fun _ => 0) r ≠ 0 := by
  obtain ⟨r, hr⟩ : ∃ r : Fin μ.dOut, r ≠ y := by
    by_contra hne
    push Not at hne
    have : Fintype.card (Fin μ.dOut) ≤ 1 := Fintype.card_le_one_iff.2 fun a b => (hne a).trans (hne b).symm
    simp at this
    omega
  refine ⟨r, ?_⟩
  rw [h, if_neg hr]
  simp only [Real.exp_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one, sub_zero]
  have : (0 : ℝ) < μ.dOut := by exact_mod_cast (by omega : 0 < μ.dOut)
  positivity

theorem Model.TracedValue.continuous {μ : Model} (h : μ.TracedValue) : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q := by
  have : (fun q : Fin μ.dOut → ℝ => μ.loss q) = fun _ _ => 1 := by
    funext q r
    exact h q r
  rw [this]
  exact continuous_const

theorem Model.TracedValue.hℓ0 {μ : Model} (h : μ.TracedValue) (hd : 0 < μ.dOut) : ∃ r, μ.loss (fun _ => 0) r ≠ 0 :=
  ⟨⟨0, hd⟩, by rw [h]; exact one_ne_zero⟩

end TensorEngine.Core.Netsor
