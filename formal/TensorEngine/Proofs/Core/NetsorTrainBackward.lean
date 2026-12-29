/- The step-1 backward rows of the trained tape (T = 2). The trained tape extends the init tape, so its limit agrees
   with the init tape's below the init horizon (`Spec.Prefix`): only the scales of the init stages whose matrix the
   init tape does not use again change. -/
import TensorEngine.Proofs.AdamNet.Horizon
import TensorEngine.Proofs.Core.NetsorBackward
import TensorEngine.Proofs.Core.NetsorRepeat

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.ParamControlled

open NonSmooth

/-! ### A layout extending another -/

section Prefix

variable {M : ℕ} {S S' : Spec M}

/-- S' extends S: a longer horizon, with the same layout and maps below S's. -/
def Spec.Prefix (S S' : Spec M) : Prop :=
  S.K ≤ S'.K ∧ ∀ a < S.K, S.mat a = S'.mat a ∧ S.tr a = S'.tr a ∧ S.σ a = S'.σ a ∧ S.φ a = S'.φ a ∧ S.ψ a = S'.ψ a

theorem usedLater_mono {mat : ℕ → Fin M} {K K' s : ℕ} (hK : K ≤ K') (h : usedLater mat K s) : usedLater mat K' s :=
  let ⟨j, hj, hm⟩ := h
  ⟨j, Finset.mem_Ioo.2 ⟨(Finset.mem_Ioo.1 hj).1, (Finset.mem_Ioo.1 hj).2.trans_le hK⟩, hm⟩

/-- The extension's layout, at the shorter horizon, has the shorter layout's limit parameters. -/
theorem Spec.Prefix.star_short (h : S.Prefix S') {k : ℕ} (hk : k ≤ S.K) :
    thetaStarG S'.mat S'.tr S'.σ S'.φ S'.ψ S.K k = S.star k := by
  have hm : MatAgree S'.mat S'.tr S'.σ S.mat S.tr S.σ S.K := fun a ha =>
    ⟨congrArg Fin.val (h.2 a ha).1.symm, (h.2 a ha).2.1.symm, (h.2 a ha).2.2.1.symm⟩
  rw [thetaStarG_val S'.φ S'.ψ hm k hk]
  exact thetaStarG_congr_at S.mat S.tr S.σ S.K k fun a ha u => by
    rw [(h.2 a (ha.trans_le hk)).2.2.2.1, (h.2 a (ha.trans_le hk)).2.2.2.2]
    exact ⟨rfl, rfl⟩

/-- **The extension's limit parameters below the shorter horizon** are the shorter layout's, except at the scales of
    the stages whose matrix the shorter horizon does not use again. -/
theorem Spec.Prefix.star (h : S.Prefix S') {k : ℕ} (hk : k ≤ S.K) :
    AgreeP (fun k0 => ¬ usedLater S'.mat S.K k0) (S.star k) (S'.star k) := by
  rw [← h.star_short hk]
  exact thetaStarG_horizon S'.σ S'.φ S'.ψ k ((quiet_unused S.K).mono hk) fun j _ hD =>
    ⟨usedLater_mono h.1, fun _ => not_not.1 hD⟩

/-- The extension's limit Gram matrices below the shorter horizon are the shorter layout's. -/
theorem Spec.Prefix.gram (h : S.Prefix S') {a : ℕ} (ha : a < S.K) :
    gramG S'.mat S'.tr S'.σ S'.φ a (S'.star a) = gramG S.mat S.tr S.σ S.φ a (S.star a) := by
  have hm : MatAgree S'.mat S'.tr S'.σ S.mat S.tr S.σ (a + 1) := fun b hb =>
    ⟨congrArg Fin.val (h.2 b (by omega)).1.symm, (h.2 b (by omega)).2.1.symm, (h.2 b (by omega)).2.2.1.symm⟩
  rw [← gram_quiet S'.σ S'.φ (h.star ha.le) ((quiet_unused S.K).mono ha.le), gramG_val S'.φ _ hm]
  exact gramG_congr_phi S.mat S.tr S.σ _ fun b hb u => by rw [(h.2 b (by omega)).2.2.2.1]

/-- The extension's limit pivots below the shorter horizon are the shorter layout's. -/
theorem Spec.Prefix.pivotStar (h : S.Prefix S') {a : ℕ} (ha : a < S.K) : S'.pivotStar a = S.pivotStar a := by
  have hm : MatAgree S'.mat S'.tr S'.σ S.mat S.tr S.σ S.K := fun b hb =>
    ⟨congrArg Fin.val (h.2 b hb).1.symm, (h.2 b hb).2.1.symm, (h.2 b hb).2.2.1.symm⟩
  show cholRec _ _ a a = cholRec _ _ a a
  rw [h.gram ha]
  exact cholRec_cls_congr _ _ _ (fun s t hs ht => hm.cls_iff hs ht) a a ha ha

/-- The extension's limit row at any later stage reads the shorter layout's limit row on the common coordinates. -/
theorem Spec.Prefix.row (h : S.Prefix S') {m : ℕ} (hm : S.K ≤ m) (ξ : Fin m → ℝ) (c : Fin S.K) :
    S'.row m ξ (Fin.castLE hm c) = S.row S.K (fun i => ξ (Fin.castLE hm i)) c := by
  have hc : (c : ℕ) + 1 ≤ S.K := c.isLt
  have hagree : MatAgree S'.mat S'.tr S'.σ S.mat S.tr S.σ (c + 1) := fun b hb =>
    ⟨congrArg Fin.val (h.2 b (by omega)).1.symm, (h.2 b (by omega)).2.1.symm, (h.2 b (by omega)).2.2.1.symm⟩
  have h1 := zG_stage S'.mat S'.tr S'.σ S'.φ S'.ψ (K := S'.K) (hc.trans hm) ξ ⟨c, Nat.lt_succ_self c⟩
  have h2 := zG_stage S.mat S.tr S.σ S.φ S.ψ (K := S.K) hc (fun i => ξ (Fin.castLE hm i)) ⟨c, Nat.lt_succ_self c⟩
  have hq := stG_quiet (tr := S'.tr) S'.σ S'.φ (c + 1) (h.star hc) ((quiet_unused S.K).mono hc)
    (fun i => ξ (Fin.castLE (hc.trans hm) i)) ⟨c, Nat.lt_succ_self c⟩ 0 (Or.inr rfl)
  change zG _ _ _ _ m _ ξ (Fin.castLE (hc.trans hm) ⟨c, Nat.lt_succ_self c⟩) =
    zG _ _ _ _ S.K _ _ (Fin.castLE hc ⟨c, Nat.lt_succ_self c⟩)
  rw [h1, h2]
  refine hq.symm.trans ?_
  show zG S'.mat S'.tr S'.σ S'.φ (c + 1) _ _ _ = _
  rw [zG_val S'.φ _ _ hagree, zG_congr_phi (φ' := S.φ) S.mat S.tr S.σ _ fun b hb u => by
    rw [(h.2 b (by omega)).2.2.2.1]]
  rfl

end Prefix

end TensorEngine.Programs.GenX.ParamControlled

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX TensorEngine.Programs.GenX.NonSmooth
  TensorEngine.Programs.GenX.ParamControlled

variable {p : Prog} {μ : Model}

/-- The trained tape extends the init tape. -/
theorem Prog.train_prefix (T : ℕ) : (p.denote p.zeroVec μ).Prefix ((p.train p.zeroVec μ.dOut T).denote μ) := by
  have hl : (p.tape p.zeroVec μ.dOut).stages.length ≤ (p.train p.zeroVec μ.dOut T).stages.length := by simp [Prog.train]
  refine ⟨hl, fun a ha => ?_⟩
  have h := p.train_pre μ.dOut T (a := a) ha
  refine ⟨Fin.ext ?_, ?_, ?_, ?_, ?_⟩ <;> simp only [Prog.denote, Tape.denote, h]
  rfl

theorem Prog.instrStage_cases {d T t k s : ℕ} :
    (∃ e, p.instrStage d T t k s = .mom (p.momMat d) e) ∨
      ∃ i, p.instrs[k]? = some i ∧ s = T - 1 ∧
        p.instrStage d T t k s = .gvar i.mat i.tr i.scale (p.exprAt d T t i.input) := by
  unfold Prog.instrStage
  rcases p.instrs[k]? with _ | i
  · exact Or.inl ⟨_, rfl⟩
  · by_cases hs : s = T - 1
    · exact Or.inr ⟨i, rfl, hs, by simp [hs]⟩
    · refine Or.inl ?_
      simp only [hs, ite_false]
      split_ifs <;> exact ⟨_, rfl⟩

/-- A stage of a later step is a moment or an instruction's G-var at that step. -/
theorem Prog.train_stage {d T a : ℕ} {st : Stage}
    (ha : (p.tape p.zeroVec d).stages.length ≤ a) (h : (p.train p.zeroVec d T).stages[a]? = some st) :
    (∃ e, st = .mom (p.momMat d) e) ∨ ∃ t k i, 0 < t ∧ t < T ∧ p.instrs[k]? = some i ∧ a = p.gS d T t k ∧
      st = .gvar i.mat i.tr i.scale (p.exprAt d T t i.input) := by
  have hlen := (List.getElem?_eq_some_iff.1 h).1
  simp only [Prog.train, List.length_append, List.length_map, List.length_range] at hlen
  have hB : 0 < p.block d T := by
    by_contra h0
    rw [Nat.eq_zero_of_not_pos h0, Nat.mul_zero] at hlen
    omega
  set n := a - (p.tape p.zeroVec d).stages.length with hn
  have hq : n / p.block d T < T - 1 := Nat.div_lt_of_lt_mul (by
    rw [Nat.mul_comm]
    omega)
  have hj : n % p.block d T < p.block d T := Nat.mod_lt _ hB
  have hoff : a = p.off d T (n / p.block d T + 1) + n % p.block d T := by
    have := Nat.div_add_mod n (p.block d T)
    rw [p.off_eq (z := p.zeroVec), Nat.add_sub_cancel]
    rw [Nat.mul_comm] at this
    omega
  generalize n / p.block d T = q at hq hoff
  generalize n % p.block d T = j at hj hoff
  have hst := p.train_slot (z := p.zeroVec) d T (t := q + 1) (by omega) (by omega) hj
  rw [← hoff, h, Option.some.injEq] at hst
  subst hst
  set t := q + 1 with htd
  have hT : 0 < T := by omega
  have hgS : ∀ k s, s = T - 1 → p.islot d T k s = j → a = p.gS d T t k := fun k s hs hk => by
    rw [hoff, Prog.gS, ite_eq_right (by omega : ¬ t = 0), ← hs, hk]
  unfold Prog.slot
  by_cases h1 : j < p.forward * T
  · simp only [h1, ite_true]
    have hk : j / T < p.forward := Nat.div_lt_of_lt_mul (Nat.mul_comm T _ ▸ h1)
    have hdm := Nat.div_add_mod' j T
    generalize j / T = k' at hk hdm ⊢
    generalize j % T = s' at hdm ⊢
    rcases Prog.instrStage_cases (p := p) (d := d) (T := T) (t := t) (k := k') (s := s') with hm | ⟨i, hi, hs, he⟩
    · exact Or.inl hm
    · refine Or.inr ⟨t, k', i, by omega, by omega, hi, hgS _ _ hs ?_, he⟩
      simp only [Prog.islot, hk, ite_true]
      exact hdm
  simp only [h1, ite_false]
  by_cases h2 : j < p.forward * T + d
  · simp only [h2, ite_true]
    exact Or.inl ⟨_, rfl⟩
  simp only [h2, ite_false]
  by_cases h3 : j < p.forward * T + d + T
  · simp only [h3, ite_true]
    split_ifs <;> exact Or.inl ⟨_, rfl⟩
  simp only [h3, ite_false]
  set j' := j - p.forward * T - d - T with hj'd
  have hdm := Nat.div_add_mod' j' T
  generalize j' / T = k' at hdm ⊢
  generalize j' % T = s' at hdm ⊢
  rcases Prog.instrStage_cases (p := p) (d := d) (T := T) (t := t) (k := p.forward + k') (s := s') with
    hm | ⟨i, hi, hs, he⟩
  · exact Or.inl hm
  · refine Or.inr ⟨t, p.forward + k', i, by omega, by omega, hi, hgS _ _ hs ?_, he⟩
    simp only [Prog.islot, show ¬ p.forward + k' < p.forward by omega, ite_false, Nat.add_sub_cancel_left]
    omega

/-- Two instructions applying one matrix in one orientation are the same one. -/
theorem Prog.instr_unique (hU : p.unshared = true) (hg : p.Good) {k k' : ℕ} {i i' : Instr}
    (hi : p.instrs[k]? = some i) (hi' : p.instrs[k']? = some i') (hm : i.mat = i'.mat) (ht : i.tr = i'.tr) :
    k = k' := by
  obtain ⟨-, -, -, htr⟩ := Prog.input_below hg hi
  obtain ⟨-, -, -, htr'⟩ := Prog.input_below hg hi'
  obtain ⟨hl, rfl⟩ := List.getElem?_eq_some_iff.1 hi
  obtain ⟨hl', rfl⟩ := List.getElem?_eq_some_iff.1 hi'
  rw [htr, htr'] at ht
  rcases lt_trichotomy k k' with h | h | h
  · obtain ⟨h1, h2⟩ := Prog.unshared_sep hU hl hl' h hm
      (Prog.plain_matrix hg.plain hl) (Prog.plain_matrix hg.plain hl')
    simp [not_le.2 h1, h2] at ht
  · exact h
  · obtain ⟨h1, h2⟩ := Prog.unshared_sep hU hl' hl h hm.symm
      (Prog.plain_matrix hg.plain hl') (Prog.plain_matrix hg.plain hl)
    simp [not_le.2 h1, h2] at ht

/-- An init stage applying an instruction's matrix in its orientation is that instruction's. -/
theorem Prog.init_use (hU : p.unshared = true) (hg : p.Good) {k a : ℕ} {i : Instr} (hi : p.instrs[k]? = some i)
    (ha : a < (p.denote p.zeroVec μ).K) (hm : ((p.denote p.zeroVec μ).mat a : ℕ) = i.mat) (htr : (p.denote p.zeroVec μ).tr a = i.tr) :
    a = p.gStage μ.dOut k := by
  have hF := hg.fwd
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length (z := p.zeroVec) μ.dOut hF
  obtain ⟨-, -, him, -⟩ := Prog.input_below hg hi
  have huse : ∀ k' (hl : k' < p.instrs.length), a = p.gStage μ.dOut k' →
      (p.tape p.zeroVec μ.dOut).stages[a]? = some (.gvar p.instrs[k'].mat p.instrs[k'].tr p.instrs[k'].scale
        (p.lower μ.dOut p.instrs[k'].input)) → a = p.gStage μ.dOut k := fun k' hl ha' hst => by
    have hm' : ((p.denote p.zeroVec μ).mat a : ℕ) = p.instrs[k'].mat := by
      rw [(Prog.denote_gvar hst).2.2]
      exact Nat.mod_eq_of_lt ((Prog.unshared_mat hU k' hl (Prog.plain_matrix hg.plain hl)).trans Prog.matrices_gt)
    have ht' : (p.denote p.zeroVec μ).tr a = p.instrs[k'].tr := by
      simp only [Prog.denote, Tape.denote, hst]
    rw [ha', p.instr_unique hU hg (List.getElem?_eq_getElem hl) hi (hm'.symm.trans hm) (ht'.symm.trans htr)]
  by_cases hav : a < p.vectors μ
  · have := Prog.vec_mat (μ := μ) hav
    omega
  by_cases haf : a < p.vectors μ + p.forward
  · obtain ⟨hl, hst, -⟩ := Prog.fwd_stage (μ := μ) hU (show a - p.vectors μ < p.forward by omega) (hg.slot (by omega))
    rw [show p.vectors μ + (a - p.vectors μ) = a by omega] at hst
    have hga : a = p.gStage μ.dOut (a - p.vectors μ) := by
      have hv : p.vectors μ = p.vecs.length + μ.dOut := rfl
      rw [Prog.gStage, ite_eq_left_iff.2 fun h' => absurd (show a - p.vectors μ < p.forward by omega) h']
      omega
    exact huse _ hl hga hst
  by_cases ham : a < p.vectors μ + p.forward + μ.dOut
  · have hmom := Prog.mom_stage_eq (μ := μ) hF (by omega) ham
    have : ((p.denote p.zeroVec μ).mat a : ℕ) = p.mats.length + p.vectors μ := by
      simp only [Prog.denote, Tape.denote, hmom, Option.map_some, Option.getD_some, Stage.mat]
      exact Nat.mod_eq_of_lt (by simp [Prog.tape, Prog.vectors])
    omega
  obtain ⟨hl, hst, -⟩ := Prog.bwd_stage (μ := μ) hU hg.plain (by omega) ha
  have hga : a = p.gStage μ.dOut (a - p.vectors μ - μ.dOut) := by
    have hv : p.vectors μ = p.vecs.length + μ.dOut := rfl
    rw [Prog.gStage, ite_eq_right_iff.2 fun h' => absurd h' (show ¬ a - p.vectors μ - μ.dOut < p.forward by omega)]
    omega
  exact huse _ hl hga hst

theorem Prog.trainMat_gvar {T a m sc : ℕ} {tr : Bool} {e : Term}
    (h : (p.train p.zeroVec μ.dOut T).stages[a]? = some (.gvar m tr sc e)) (hm : m < p.mats.length) :
    (((p.train p.zeroVec μ.dOut T).denote μ).mat a : ℕ) = m := by
  rw [(Tape.denote_gvar h).2.2]
  exact Nat.mod_eq_of_lt (hm.trans Prog.matrices_gt)

theorem Prog.trainMat_mom {T a : ℕ} {e : Term} (h : (p.train p.zeroVec μ.dOut T).stages[a]? = some (.mom (p.momMat μ.dOut) e)) :
    (((p.train p.zeroVec μ.dOut T).denote μ).mat a : ℕ) = p.momMat μ.dOut := by
  simp only [Tape.denote, h, Option.map_some, Option.getD_some, Stage.mat]
  exact Nat.mod_eq_of_lt (by
    simp [Prog.momMat, Prog.train, Prog.tape]
    omega)

/-- A later step's stage on a program matrix is an instruction's G-var at that step. -/
theorem Prog.train_use (hg : p.Good) {T a : ℕ} (hK : (p.denote p.zeroVec μ).K ≤ a) (ha : a < ((p.train p.zeroVec μ.dOut T).denote μ).K)
    (hm : (((p.train p.zeroVec μ.dOut T).denote μ).mat a : ℕ) < p.mats.length) :
    ∃ t k i, 0 < t ∧ t < T ∧ p.instrs[k]? = some i ∧ a = p.gS μ.dOut T t k ∧
      (((p.train p.zeroVec μ.dOut T).denote μ).mat a : ℕ) = i.mat ∧ ((p.train p.zeroVec μ.dOut T).denote μ).tr a = i.tr := by
  obtain ⟨st, hst⟩ : ∃ st, (p.train p.zeroVec μ.dOut T).stages[a]? = some st := ⟨_, List.getElem?_eq_getElem ha⟩
  rcases Prog.train_stage hK hst with ⟨e, rfl⟩ | ⟨t, k, i, ht0, htT, hi, rfl, rfl⟩
  · rw [p.trainMat_mom hst] at hm
    simp only [Prog.momMat] at hm
    omega
  · exact ⟨t, k, i, ht0, htT, hi, rfl, p.trainMat_gvar hst (Prog.input_below hg hi).2.2.1,
      by simp only [Tape.denote, hst]⟩

/-- An instruction's class on the trained tape is its own use at each step and nothing else. -/
theorem Prog.train_cls (hU : p.unshared = true) (hg : p.Good) {T k a : ℕ} {i : Instr} (hT : 0 < T)
    (hi : p.instrs[k]? = some i) (ha : a < ((p.train p.zeroVec μ.dOut T).denote μ).K)
    (hc : cls ((p.train p.zeroVec μ.dOut T).denote μ).mat ((p.train p.zeroVec μ.dOut T).denote μ).tr a =
      cls ((p.train p.zeroVec μ.dOut T).denote μ).mat ((p.train p.zeroVec μ.dOut T).denote μ).tr (p.gStage μ.dOut k)) :
    ∃ t < T, a = p.gS μ.dOut T t k := by
  have hP := p.train_prefix (μ := μ) T
  obtain ⟨-, -, him, -⟩ := Prog.input_below hg hi
  have hst := p.train_gvar (z := p.zeroVec) μ hg (T := T) (t := 0) hT hi
  rw [Prog.gS, ite_eq_left rfl] at hst
  have hmk : (((p.train p.zeroVec μ.dOut T).denote μ).mat (p.gStage μ.dOut k) : ℕ) = i.mat := p.trainMat_gvar hst him
  have htk : ((p.train p.zeroVec μ.dOut T).denote μ).tr (p.gStage μ.dOut k) = i.tr := by
    simp only [Tape.denote, hst]
  obtain ⟨hm, htr⟩ := (cls_eq_iff _ _).1 hc
  have hmv := congrArg Fin.val hm
  rw [hmk] at hmv
  rw [htk] at htr
  by_cases haK : a < (p.denote p.zeroVec μ).K
  · refine ⟨0, hT, ?_⟩
    rw [Prog.gS, ite_eq_left rfl]
    exact p.init_use hU hg hi haK ((congrArg Fin.val (hP.2 a haK).1).trans hmv) ((hP.2 a haK).2.1.trans htr)
  obtain ⟨t, k', i', -, htT, hi', rfl, hm', htr'⟩ := p.train_use hg (not_lt.1 haK) ha (hmv ▸ him)
  rw [hm'] at hmv
  rw [htr'] at htr
  exact ⟨t, htT, by rw [p.instr_unique hU hg hi' hi hmv htr]⟩

/-! ### Leads of the step-1 backward inputs (T = 2) -/

/-- A term read at a stage's limit row has polynomial growth. -/
theorem Term.pb_row {M : ℕ} {S : Spec M} (hℓ : Continuous fun q : Fin μ.dOut → ℝ => μ.loss q)
    (hφ : PhiPB S.mat S.tr S.σ S.φ S.ψ S.K) {s : ℕ} (hs : s ≤ S.K) (e : Term) {b : ℕ} (m : Fin b → ℝ) (r : ℕ) :
    PB fun ξ => e.eval μ (coord (S.row s ξ)) (coord m) r := by
  obtain ⟨hm, ⟨δ, hδ, C, q, hC, hb⟩, -⟩ := e.regular μ hℓ m r (k := s)
  exact PB.comp_pb (g := fun u : Fin s → ℝ => e.eval μ (coord u) (coord m) r)
    ⟨hm.comp (measurable_const.prodMk measurable_id), C, q, hC, fun u => hb m u (by simp [hδ.le])⟩
    fun j => pb_stG_star S.mat S.tr S.σ S.φ S.ψ hφ s hs j 0

/-- A lead in `t` plus a function free of `t`, of polynomial growth, leads in `t`. -/
theorem Lead.of_free {a : ℕ} {t : Fin a} {f A B : (Fin a → ℝ) → ℝ} (hf : PB f) (hA : Lead t A)
    (hB : ∀ ξ x, B (Function.update ξ t x) = B ξ) (h : ∀ ξ, f ξ = A ξ + B ξ) : Lead t f :=
  ⟨hf, fun ξ => by
    obtain ⟨α, β, hα, hA'⟩ := hA.2 ξ
    exact ⟨α, β + B ξ, hα, fun x => by rw [h, hA', hB, add_assoc]⟩⟩

/-- The trained tape's layout at T = 2. -/
abbrev Prog.trained (p : Prog) (μ : Model) : Spec (p.matrices μ) := (p.train p.zeroVec μ.dOut 2).denote μ

/-- A term read at the trained tape's limit row and moments of stage `s`. -/
def Prog.evT (p : Prog) (μ : Model) (s : ℕ) (e : Term) (ξ : Fin s → ℝ) : ℝ :=
  e.eval μ (coord ((p.trained μ).row s ξ)) (coord fun c : Fin s => pg ((p.trained μ).star s) 4 c c) 0

/-- Every VJP a step-1 backward input applies is nonzero, at its limit row, with positive probability (automatic for
    a kernel whose derivative never vanishes, such as tanh). -/
def Prog.GateOpen (p : Prog) (μ : Model) : Prop :=
  ∀ j i f dy x, p.forward ≤ j → p.instrs[j]? = some i → i.input = .vjp f dy x →
    0 < stdPi (p.gS μ.dOut 2 1 j) {ξ | f.vjp 1 (p.evT μ (p.gS μ.dOut 2 1 j) (p.exprAt μ.dOut 2 1 x) ξ) ≠ 0}

/-- The gates are open when every step-1 backward VJP's derivative never vanishes. -/
theorem Prog.gateOpen_of (h : ∀ j i f dy x, p.forward ≤ j → p.instrs[j]? = some i → i.input = .vjp f dy x →
    ∀ y, f.vjp 1 y ≠ 0) : p.GateOpen μ := fun j i f dy x hj hi he => by
  simp [h j i f dy x hj hi he]

/-- A coordinate of the init tape in a later stage's limit row of the trained tape is the init tape's. -/
theorem Prog.trained_coord {s i : ℕ} (hs : (p.denote p.zeroVec μ).K ≤ s) (hi : i < (p.denote p.zeroVec μ).K) (ξ : Fin s → ℝ) :
    coord ((p.trained μ).row s ξ) i = coord ((p.denote p.zeroVec μ).row (p.denote p.zeroVec μ).K fun c => ξ (Fin.castLE hs c)) i := by
  simp only [coord, hi, hi.trans_le hs, dite_true]
  exact (p.train_prefix 2).row hs ξ ⟨i, hi⟩

/-- An initial vector's or forward G-var's coordinate of any limit row is its pivot times its own coordinate. -/
theorem Prog.trained_own (hU : p.unshared = true) {s i : ℕ} (hi : i < p.vectors μ + p.forward)
    (hg : p.IsG μ i) (ξ : Fin s → ℝ) :
    coord ((p.trained μ).row s ξ) i = (p.denote p.zeroVec μ).pivotStar i * coord ξ i := by
  have hK : i < (p.denote p.zeroVec μ).K := by
    have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut :=
      p.tape_length (z := p.zeroVec) μ.dOut (Prog.unshared_forward hU)
    have := Prog.unshared_forward hU
    simp only [Prog.vectors] at hi
    omega
  have hP := p.train_prefix (μ := μ) 2
  have hf : ∀ t < i, (p.trained μ).mat t ≠ (p.trained μ).mat i := fun t ht => by
    rw [← (hP.2 t (ht.trans hK)).1, ← (hP.2 i hK).1]
    exact Prog.fresh hU hi hg t ht
  rw [Spec.coord_row _ hf, hP.pivotStar hK]

/-- A zero-start vector's coordinate of any limit row is 0. -/
theorem Prog.trained_zero (hU : p.unshared = true) {s i : ℕ} (hz : p.zeroVec i = true) (ξ : Fin s → ℝ) :
    coord ((p.trained μ).row s ξ) i = 0 := by
  have hi : i < p.vectors μ := Prog.vecs_lt_vectors (p.zeroVec_lt hz)
  rw [p.trained_own hU (by omega) (Or.inl hi) ξ, Prog.pivotStar_zero hU hz, zero_mul]

/-- An initial vector's coordinate of a later limit row is its own coordinate. -/
theorem Prog.trained_vec (hU : p.unshared = true) {s i : ℕ} (hs : (p.denote p.zeroVec μ).K ≤ s) (hi : i < p.vectors μ)
    (hz : p.zeroVec i = false) (ξ : Fin s → ℝ) : coord ((p.trained μ).row s ξ) i = coord ξ i := by
  have hK : i < (p.denote p.zeroVec μ).K := by
    have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut :=
      p.tape_length (z := p.zeroVec) μ.dOut (Prog.unshared_forward hU)
    simp only [Prog.vectors] at hi
    omega
  rw [p.trained_coord hs hK, Spec.row, Prog.coord_zG_vec hU hi hz hK]
  simp only [coord, hK.trans_le hs, dite_true]
  rfl

theorem coord_update_ne {a : ℕ} (ξ : Fin a → ℝ) {t : Fin a} {i : ℕ} (h : i ≠ t) (x : ℝ) :
    coord (Function.update ξ t x) i = coord ξ i := by
  by_cases hi : i < a
  · simp only [coord, hi, dite_true]
    exact Function.update_of_ne (fun e : (⟨i, hi⟩ : Fin a) = t => h (congrArg Fin.val e)) x ξ
  · simp [coord, hi]

/-- A stage's limit row coordinate of the trained tape, as a function of the Gaussian row, has polynomial growth. -/
theorem Prog.pb_trained_coord (h : p.Env μ) {s : ℕ}
    (hsK : s ≤ (p.trained μ).K) (i : ℕ) : PB fun ξ => coord ((p.trained μ).row s ξ) i :=
  Term.pb_row (S := p.trained μ) h.loss (Tape.phiPB h.loss) hsK (.row i) (fun _ : Fin 0 => (0 : ℝ)) 0

/-- A coordinate of a limit row of the trained tape does not read a later row coordinate. -/
theorem Prog.row_free {s c : ℕ} {t : Fin s} (hct : c < t) (ξ : Fin s → ℝ) (x : ℝ) :
    coord ((p.trained μ).row s (Function.update ξ t x)) c = coord ((p.trained μ).row s ξ) c := by
  have hc : c < s := hct.trans t.isLt
  simp only [coord, hc, dite_true]
  exact stG_update_lt (p.trained μ).mat (p.trained μ).tr (p.trained μ).σ (p.trained μ).φ _ ξ t x ⟨c, hc⟩ hct 0

/-- A term reading rows below `b`, at a limit row of the trained tape, does not read a row coordinate from `b` on. -/
theorem Prog.trained_free {s : ℕ} {e : Term} {R b : ℕ} (he : e.Below μ.dOut R b) (m : ℕ → ℝ) {t : Fin s}
    (ht : b ≤ t) {r : ℕ} (hr : r < R) (ξ : Fin s → ℝ) (x : ℝ) :
    e.eval μ (coord ((p.trained μ).row s (Function.update ξ t x))) m r = e.eval μ (coord ((p.trained μ).row s ξ)) m r :=
  Term.eval_congr (fun _ _ => rfl) e (fun _ hi => p.row_free (by omega) ξ x) he r hr

/-- The step-1 seed leads in a readout row's coordinate: the loss gradient at the step-1 readout is nonzero, and the
    step-0 readout's change reads no readout row. -/
theorem Prog.seed1_lead (h : p.Env μ) (hne : ∀ v, ∃ r, μ.loss v r ≠ 0) {s : ℕ}
    (hs : (p.denote p.zeroVec μ).K ≤ s) (hsK : s ≤ (p.trained μ).K) {q : ℕ} (hq : q < p.params.length) :
    ∃ t : Fin s, Lead t (p.evT μ s (p.exprAt μ.dOut 2 1 (.mul (.c q) .seed))) := by
  set M := coord fun c : Fin s => pg ((p.trained μ).star s) 4 c c with hM
  obtain ⟨r0, hr0⟩ := hne fun r => (p.logit μ.dOut 2 1).eval μ (fun _ => 0) M r
  have hv : ∀ r : Fin μ.dOut, p.vecs.length + r < s := fun r => (Prog.ro_lt_vectors (μ := μ) r.2).trans_le (by
    have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut :=
      p.tape_length (z := p.zeroVec) μ.dOut (Prog.unshared_forward h.unshared)
    simp only [Prog.vectors]
    omega)
  have hcoord : ∀ ξ (r : Fin μ.dOut), coord ((p.trained μ).row s ξ) (p.vecs.length + r) =
      ξ ⟨p.vecs.length + r, hv r⟩ := fun ξ r => by
    rw [p.trained_vec h.unshared hs (Prog.ro_lt_vectors r.2) (p.zeroVec_ge (by omega))]
    simp only [coord, hv r, dite_true]
  set L : Fin μ.dOut → ℝ := μ.loss fun r => (p.logit μ.dOut 2 1).eval μ (fun _ => 0) M r with hL
  set R : Term := .mul (rate2 p.scale) (.mul (.loss (p.logit μ.dOut 2 0)) (p.lower μ.dOut p.readout))
    with hR
  have he : p.exprAt μ.dOut 2 1 (.mul (.c q) .seed) =
      .mul (.c q) (.sum (.mul (.loss (p.logit μ.dOut 2 1)) (.add (.rowR p.vecs.length) R))) := by
    rw [Prog.exprAt_mul, Prog.exprAt_c, Prog.exprAt]
    simp [addAll, Prog.exprAt_zero, hR]
  refine ⟨⟨p.vecs.length + r0, hv r0⟩, Lead.of_free (Term.pb_row (S := p.trained μ) h.loss (Tape.phiPB h.loss)
    hsK _ _ 0) (lead_sum (fun r : Fin μ.dOut => (⟨p.vecs.length + r, hv r⟩ : Fin s))
      (fun r r' e => Fin.ext (by simpa using congrArg Fin.val e)) (fun r => μ.κ q * L r) r0
      (mul_ne_zero (h.kappa q hq) hr0))
    (B := fun ξ => ∑ r : Fin μ.dOut, μ.κ q * L r * R.eval μ (coord ((p.trained μ).row s ξ)) M r) ?_ ?_⟩
  · intro ξ x
    refine Finset.sum_congr rfl fun r _ => ?_
    have hI : ∀ i, (i < p.vecs.length ∨ ∃ j' < p.forward, p.gStage μ.dOut j' = i) → ∀ ξ x,
        coord ((p.trained μ).row s (Function.update ξ ⟨p.vecs.length + r0, hv r0⟩ x)) i =
          coord ((p.trained μ).row s ξ) i := fun i hi ξ x => by
      have hi' : i < p.vectors μ + p.forward := by
        rcases hi with hi | ⟨j', hj', rfl⟩
        · simp only [Prog.vectors]
          omega
        · simp only [Prog.gStage, hj', ite_true, Prog.vectors]
          omega
      have hne : i ≠ p.vecs.length + r0 := by
        rcases hi with hi | ⟨j', hj', rfl⟩
        · omega
        · simp only [Prog.gStage, hj', ite_true]
          omega
      rw [p.trained_own h.unshared hi' (Prog.plain_isG h.good hi'),
        p.trained_own h.unshared hi' (Prog.plain_isG h.good hi'), coord_update_ne ξ hne x]
    have hrd := (Prog.eval_rd p μ (fun ξ => coord ((p.trained μ).row s ξ)) M r ⟨p.vecs.length + r0, hv r0⟩
      p.forward p.vecs.length (fun i _ => p.pb_trained_coord h hsK i) hI p.readout h.good.readout h.vjpFree).2 ξ x
    simp only [hR, Term.eval, hrd, rate2]
  · intro ξ
    simp only [Prog.evT, he, Term.eval, Fin.is_lt, dite_true, Fin.eta, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun r _ => ?_
    rw [hcoord]
    simp only [hL, Term.eval]
    ring

theorem Prog.gS_one (d k : ℕ) : p.gS d 2 1 k = (p.tape p.zeroVec d).stages.length + p.islot d 2 k 1 := by
  simp only [Prog.gS, one_ne_zero, ite_false]
  rw [p.off_eq (z := p.zeroVec)]
  simp

/-- A G-var's use at step 1 is its init use's class and that class's only other use. -/
theorem Prog.step1_cls (hU : p.unshared = true) (hg : p.Good) {j : ℕ} {i : Instr} (hi : p.instrs[j]? = some i) :
    cls (p.trained μ).mat (p.trained μ).tr (p.gStage μ.dOut j) =
        cls (p.trained μ).mat (p.trained μ).tr (p.gS μ.dOut 2 1 j) ∧
      ∀ t < p.gS μ.dOut 2 1 j, cls (p.trained μ).mat (p.trained μ).tr t =
        cls (p.trained μ).mat (p.trained μ).tr (p.gS μ.dOut 2 1 j) → t = p.gStage μ.dOut j := by
  have h0 := p.train_gvar (z := p.zeroVec) μ hg (T := 2) (t := 0) (by norm_num) hi
  have h1 := p.train_gvar (z := p.zeroVec) μ hg (T := 2) (t := 1) (by norm_num) hi
  rw [Prog.gS, ite_eq_left rfl] at h0
  have hc : cls (p.trained μ).mat (p.trained μ).tr (p.gStage μ.dOut j) =
      cls (p.trained μ).mat (p.trained μ).tr (p.gS μ.dOut 2 1 j) := by
    refine (cls_eq_iff _ _).2 ⟨Fin.ext ?_, ?_⟩
    · rw [(Tape.denote_gvar h0).2.2, (Tape.denote_gvar h1).2.2]
    · simp only [Tape.denote, h0, h1]
  refine ⟨hc, fun t ht htc => ?_⟩
  have hK : p.gS μ.dOut 2 1 j < (p.trained μ).K := (List.getElem?_eq_some_iff.1 h1).1
  obtain ⟨t', ht', rfl⟩ := p.train_cls hU hg (by norm_num) hi (ht.trans hK) (htc.trans hc.symm)
  interval_cases t'
  · rw [Prog.gS, ite_eq_left rfl]
  · exact absurd ht (lt_irrefl _)

/-- The second moment of step-1 G-var `j`'s input at its limit row of the trained tape. -/
abbrev Prog.gram1 (p : Prog) (μ : Model) (j : ℕ) : ℝ :=
  gramG (p.trained μ).mat (p.trained μ).tr (p.trained μ).σ (p.trained μ).φ (p.gS μ.dOut 2 1 j)
    ((p.trained μ).star (p.gS μ.dOut 2 1 j)) (p.gS μ.dOut 2 1 j) (p.gS μ.dOut 2 1 j)

/-- A step-1 backward G-var, read at a later stage's row, leads in a coordinate past the forward stages: its own when
    its limit pivot is nonzero, else its init use's, which it then repeats (`zG_repeat`) with a nonzero factor. -/
theorem Prog.g1_lead (h : p.Env μ) (hz : p.zvecs = []) {s j : ℕ} (hsK : s ≤ (p.trained μ).K)
    (hj : p.bwdOk j = true) (hjs : p.gS μ.dOut 2 1 j < s) (hP : 0 < p.gram1 μ j) :
    ∃ t : Fin s, Lead t (p.evT μ s (p.exprAt μ.dOut 2 1 (.g j))) := by
  have hφ := Tape.phiPB (t := p.train p.zeroVec μ.dOut 2) h.loss
  obtain ⟨hF, hjl, hpos⟩ := Prog.bwd_pivot h j ((Prog.atInit_nil hz).symm ▸ hj)
  have hi : p.instrs[j]? = some p.instrs[j] := List.getElem?_eq_getElem hjl
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut :=
    p.tape_length (z := p.zeroVec) μ.dOut h.good.fwd
  have hgs : p.gStage μ.dOut j = p.vectors μ + μ.dOut + j := by
    simp only [Prog.gStage, Prog.vectors, ite_eq_right (not_lt.2 hF)]
  have hgK : p.gStage μ.dOut j < (p.denote p.zeroVec μ).K := by
    rw [hgs, hKl]
    simp only [Prog.vectors]
    omega
  have hKa : (p.denote p.zeroVec μ).K ≤ p.gS μ.dOut 2 1 j := by
    rw [Prog.gS_one]
    exact Nat.le_add_right _ _
  have hga : p.gStage μ.dOut j < p.gS μ.dOut 2 1 j := hgK.trans_le hKa
  obtain ⟨hcls, hone⟩ := p.step1_cls (μ := μ) h.unshared h.good hi
  have hlead : ∃ t : Fin s, p.vectors μ + p.forward ≤ t ∧
      Lead t fun ξ => coord ((p.trained μ).row s ξ) (p.gS μ.dOut 2 1 j) := by
    have hrow : (fun ξ => coord ((p.trained μ).row s ξ) (p.gS μ.dOut 2 1 j)) =
        fun ξ => (p.trained μ).row s ξ ⟨p.gS μ.dOut 2 1 j, hjs⟩ := funext fun ξ => by
      simp only [coord, hjs, dite_true]
    rw [hrow]
    by_cases hk0 : (p.trained μ).pivotStar (p.gS μ.dOut 2 1 j) = 0
    · have hs0 : (p.trained μ).pivotStar (p.gStage μ.dOut j) ≠ 0 := by
        rw [(p.train_prefix 2).pivotStar hgK]
        exact hpos.ne'
      obtain ⟨c, hle, -, -, -, hZ⟩ := zG_repeat hφ hga hjs hsK hcls hone hs0 hk0
      have hc : c ≠ 0 := fun h0 => by
        rw [h0, zero_mul] at hle
        exact absurd hle (not_le.2 hP)
      refine ⟨⟨p.gStage μ.dOut j, hga.trans hjs⟩, ?_, ?_⟩
      · show p.vectors μ + p.forward ≤ p.gStage μ.dOut j
        rw [hgs]
        omega
      have hl := zG_lead _ _ _ _ _ hφ hsK ⟨p.gStage μ.dOut j, hga.trans hjs⟩
        ((Spec.pg_diag _ (hga.trans hjs)).trans_ne hs0)
      exact (funext hZ : _) ▸ Lead.const_mul hl hc
    · refine ⟨⟨p.gS μ.dOut 2 1 j, hjs⟩, ?_, zG_lead _ _ _ _ _ hφ hsK _
      ((Spec.pg_diag _ hjs).trans_ne hk0)⟩
      have : p.vectors μ + p.forward ≤ (p.denote p.zeroVec μ).K := by
        rw [hKl]
        simp only [Prog.vectors]
        omega
      exact this.trans hKa
  obtain ⟨t, ht, hl⟩ := hlead
  refine ⟨t, ?_⟩
  have he : p.exprAt μ.dOut 2 1 (.g j) = p.exprAt μ.dOut 2 1 (.g j) := rfl
  conv at he =>
    rhs
    rw [Prog.exprAt]
  simp only [one_ne_zero, ite_false, hi] at he
  rcases hf : p.useOf p.instrs[j].mat false with _ | f
  · simp only [hf] at he
    rw [he]
    exact hl
  rcases hb : p.useOf p.instrs[j].mat true with _ | b
  · simp only [hf, hb] at he
    rw [he]
    exact hl
  obtain ⟨-, -, -, htr⟩ := Prog.input_below h.good hi
  obtain ⟨fi, hfi⟩ := Prog.useOf_mem hf
  have hftr : f.tr = false := (by simpa using List.find?_some hf : _ ∧ _).2
  obtain ⟨-, hfb, -, hftr'⟩ := Prog.input_below h.good hfi
  have hfiF : fi < p.forward := by
    rw [hftr] at hftr'
    simpa using hftr'
  have hX : (p.lower μ.dOut f.input).Below μ.dOut 1 (p.vectors μ + p.forward) :=
    p.lower_below μ (fun j' hj' => by
      simp only [Prog.gStage, show j' < p.forward by omega, ite_true]
      omega) ((Nat.le_add_right _ _).trans (Nat.le_add_right _ _))
      (fun h' => absurd (decide_eq_true_iff.1 h') (not_le.2 hfiF)) f.input hfb
  simp only [hf, hb, htr, decide_eq_true hF, ite_true, addAll, List.ofFn_succ, List.ofFn_zero, List.foldl,
    Fin.val_zero, Prog.exprAt_zero] at he
  rw [he]
  refine Lead.of_free (Term.pb_row (S := p.trained μ) h.loss hφ hsK _ _ 0) hl
    (B := fun ξ => p.evT μ s ((rate3 f.scale p.instrs[j].scale).mul ((Term.mom (p.mS μ.dOut 2 1 j 0)).mul
      (p.lower μ.dOut f.input))) ξ) (fun ξ x => ?_) fun ξ => rfl
  simp only [Prog.evT, Term.eval, p.trained_free hX _ ht Nat.zero_lt_one ξ x, rate3, rate2]

/-- A step-1 backward input's base, the seed or an earlier backward G-var, leads at a later stage's row. -/
theorem Prog.base1_lead (h : p.Env μ) (hz : p.zvecs = []) (hne : ∀ v, ∃ r, μ.loss v r ≠ 0) {s : ℕ}
    (hs : (p.denote p.zeroVec μ).K ≤ s) (hsK : s ≤ (p.trained μ).K) {ok : ℕ → Bool}
    (hok : ∀ j, ok j = true → p.bwdOk j = true ∧ p.gS μ.dOut 2 1 j < s ∧ 0 < p.gram1 μ j)
    {e : Expr} (he : e.cotBase p.params.length ok = true) :
    ∃ t : Fin s, Lead t (p.evT μ s (p.exprAt μ.dOut 2 1 e)) := by
  cases e with
  | mul a b =>
    cases a with
    | c q =>
      cases b with
      | seed => exact p.seed1_lead h hne hs hsK (by simpa [Expr.cotBase] using he)
      | _ => simp [Expr.cotBase] at he
    | _ => simp [Expr.cotBase] at he
  | g j =>
    obtain ⟨hj, hjs, hP⟩ := hok j he
    exact p.g1_lead h hz hsK hj hjs hP
  | _ => simp [Expr.cotBase] at he

/-- A step-1 backward input, scaled by a nonzero constant, has a positive second moment at a later stage's row, given
    its VJP's gate is open there. -/
theorem Prog.cot1_pos (h : p.Env μ) (hz : p.zvecs = []) (hne : ∀ v, ∃ r, μ.loss v r ≠ 0) {s : ℕ}
    (hs : (p.denote p.zeroVec μ).K ≤ s) (hsK : s ≤ (p.trained μ).K) {ok : ℕ → Bool}
    (hok : ∀ j, ok j = true → p.bwdOk j = true ∧ p.gS μ.dOut 2 1 j < s ∧ 0 < p.gram1 μ j)
    {e : Expr} (he : e.cot p.params.length p.vecs.length p.forward ok = true)
    (hgate : ∀ f dy x, e = .vjp f dy x → 0 < stdPi s {ξ | f.vjp 1 (p.evT μ s (p.exprAt μ.dOut 2 1 x) ξ) ≠ 0})
    {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * p.evT μ s (p.exprAt μ.dOut 2 1 e) ξ) * (c * p.evT μ s (p.exprAt μ.dOut 2 1 e) ξ) ∂(stdPi s) := by
  cases e with
  | vjp f dy x =>
    simp only [Expr.cot, Bool.and_eq_true] at he
    obtain ⟨t, ht⟩ := p.base1_lead h hz hne hs hsK hok he.1
    have hX := Term.pb_row (S := p.trained μ) h.loss (Tape.phiPB h.loss) hsK (p.exprAt μ.dOut 2 1 x)
      (fun c : Fin s => pg ((p.trained μ).star s) 4 c c) 0
    have := integral_sq_lead_mul_pos t ht.1 (pb_vjp_one hX f) ht.2 (hgate f dy x rfl) hc
    rw [Prog.exprAt_vjp]
    refine lt_of_lt_of_eq this (integral_congr_ae (ae_of_all _ fun ξ => ?_))
    show _ = (c * f.vjp (p.evT μ s (p.exprAt μ.dOut 2 1 dy) ξ) (p.evT μ s (p.exprAt μ.dOut 2 1 x) ξ)) *
      (c * f.vjp (p.evT μ s (p.exprAt μ.dOut 2 1 dy) ξ) (p.evT μ s (p.exprAt μ.dOut 2 1 x) ξ))
    rw [Kernel.vjp_mul f (p.evT μ s (p.exprAt μ.dOut 2 1 dy) ξ)]
    rfl
  | _ =>
    obtain ⟨t, ht⟩ := p.base1_lead h hz hne hs hsK hok (e := _) (by simpa [Expr.cot] using he)
    exact Lead.sq_pos ht hc

/-- **A marked backward G-var's step-1 use has a positive second moment** at its limit row of the trained tape (T = 2),
    given every step-1 VJP gate is open (`Prog.GateOpen`): its input leads in a coordinate, by induction over the
    earlier marked G-vars. Its pivot can still vanish (the use repeats its init use); `Prog.step1_sq_pos` is what
    survives. `GateOpen` holds for tanh (`Prog.gateOpen_of`) and, under `Prog.gateFresh`, for every kernel
    (`Prog.gateOpen`). `hne` is `Model.Proved.loss`'s second half. -/
theorem Prog.step1_gram_pos (h : p.Env μ) (hz : p.zvecs = []) (hne : ∀ v, ∃ r, μ.loss v r ≠ 0)
    (hgate : p.GateOpen μ) : ∀ j, p.bwdOk j = true → 0 < p.gram1 μ j := by
  intro j
  induction j using Nat.strong_induction_on with
  | _ j ih =>
  intro hj
  obtain ⟨hF, hjl, -⟩ := Prog.bwd_pivot h j ((Prog.atInit_nil hz).symm ▸ hj)
  have hi : p.instrs[j]? = some p.instrs[j] := List.getElem?_eq_getElem hjl
  have hj' := hj
  unfold Prog.bwdOk at hj'
  rw [hi] at hj'
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hj'
  obtain ⟨⟨-, hsc, -⟩, hcot⟩ := hj'
  have hst := p.train_gvar (z := p.zeroVec) μ h.good (T := 2) (t := 1) (by norm_num) hi
  obtain ⟨hσ, hφ, -⟩ := Tape.denote_gvar (μ := μ) hst
  have hKa : (p.denote p.zeroVec μ).K ≤ p.gS μ.dOut 2 1 j := by
    rw [Prog.gS_one]
    exact Nat.le_add_right _ _
  have hsK : p.gS μ.dOut 2 1 j ≤ (p.trained μ).K := (List.getElem?_eq_some_iff.1 hst).1.le
  have hok : ∀ j', (if j' < j then p.bwdOk j' else false) = true →
      p.bwdOk j' = true ∧ p.gS μ.dOut 2 1 j' < p.gS μ.dOut 2 1 j ∧ 0 < p.gram1 μ j' := by
    intro j' hj'
    by_cases hlt : j' < j
    · rw [ite_eq_left_iff.2 (fun h' => absurd hlt h')] at hj'
      refine ⟨hj', ?_, ih j' hlt hj'⟩
      have hF' := (Prog.bwd_pivot h j' ((Prog.atInit_nil hz).symm ▸ hj')).1
      simp only [Prog.gS_one, Prog.islot, ite_eq_right (not_lt.2 hF), ite_eq_right (not_lt.2 hF')]
      omega
    · simp [hlt] at hj'
  refine lt_of_lt_of_eq (p.cot1_pos h hz hne hKa hsK hok hcot (fun f dy x he => hgate j _ f dy x hF hi he)
    (h.kappa _ hsc)) ?_
  unfold Prog.gram1 gramG
  refine integral_congr_ae (ae_of_all _ fun ξ => ?_)
  simp only [inpM, le_refl, ↓reduceDIte, hσ, hφ]
  rfl

/-- **A marked backward G-var's step-1 limit coordinate has a positive second moment** in the trained tape's final
    limit row (T = 2), whether its pivot is positive or its use repeats its init use (`zG_repeat_sq_pos`); premises
    as `Prog.step1_gram_pos`. -/
theorem Prog.step1_sq_pos (h : p.Env μ) (hz : p.zvecs = []) (hne : ∀ v, ∃ r, μ.loss v r ≠ 0)
    (hgate : p.GateOpen μ) {j : ℕ} (hj : p.bwdOk j = true) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * coord ((p.trained μ).row (p.trained μ).K ξ) (p.gS μ.dOut 2 1 j)) *
      (c * coord ((p.trained μ).row (p.trained μ).K ξ) (p.gS μ.dOut 2 1 j)) ∂(stdPi (p.trained μ).K) := by
  obtain ⟨hF, hjl, hpos⟩ := Prog.bwd_pivot h j ((Prog.atInit_nil hz).symm ▸ hj)
  have hi : p.instrs[j]? = some p.instrs[j] := List.getElem?_eq_getElem hjl
  have hjK : p.gS μ.dOut 2 1 j < (p.trained μ).K :=
    (List.getElem?_eq_some_iff.1 (p.train_gvar (z := p.zeroVec) μ h.good (T := 2) (t := 1) (by norm_num) hi)).1
  have hKl : (p.denote p.zeroVec μ).K = p.vecs.length + μ.dOut + p.instrs.length + μ.dOut := p.tape_length (z := p.zeroVec) μ.dOut h.good.fwd
  have hgK : p.gStage μ.dOut j < (p.denote p.zeroVec μ).K := by
    simp only [Prog.gStage, ite_eq_right (not_lt.2 hF)]
    omega
  have hga : p.gStage μ.dOut j < p.gS μ.dOut 2 1 j := hgK.trans_le (by
    rw [Prog.gS_one]
    exact Nat.le_add_right _ _)
  obtain ⟨hcls, hone⟩ := p.step1_cls (μ := μ) h.unshared h.good hi
  have hs0 : (p.trained μ).pivotStar (p.gStage μ.dOut j) ≠ 0 := by
    rw [(p.train_prefix 2).pivotStar hgK]
    exact hpos.ne'
  simp only [coord, hjK, dite_true]
  exact zG_repeat_sq_pos (Tape.phiPB h.loss) hga hjK le_rfl hcls hone hs0
    (p.step1_gram_pos h hz hne hgate j hj) hc

end TensorEngine.Core.Netsor
