/- The sign program of one ε = 0 Adam step (`Eps0SignDefs.lean`) is a program with piecewise nonlinearities, and its
   kinks have no atom in the limit when ℓ'(0) ≠ 0 and act, act' vanish only on Lebesgue-null sets (`SgReg`).

   sign x = 1[x > 0] − 1[−x > 0] (`pw_sign`). The kinks are κ = act(h1_0) (in M), δx1_0 act'(h1_0) (in h1_1),
   ℓ'(f_0) act(h2_0) (in v_1) and δh2_0 (in h2_1). In the limit h1*_0, v*_0, h2*_0, δx1*_0 are G-var coordinates of
   the row map with nonzero pivots (first uses of their class: the inputs 1, 1, act(h1*_0), δh2*_0 are a.s. nonzero),
   hence absolutely continuous (`GenX.NonSmooth.zG_noAtom`); f*_0 = E[v*_0 act(h2*_0)] = 0 (odd in v*_0), so
   ℓ'(f*_0) = ℓ'(0) ≠ 0. -/
import TensorEngine.Proofs.Programs.Adam.Eps0SignDefs
import TensorEngine.Proofs.Programs.OddGauss

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.AdamMlp

open GenX GenX.NonSmooth

/-- The hypotheses: ε = 0, bias correction defined (β₁, β₂ ≠ 1), act, act', ℓ' Lipschitz, act' bounded,
    ℓ'(0) ≠ 0, and act, act' vanish only on Lebesgue-null sets. -/
structure SgReg (c : Cfg) : Prop where
  eps : c.ε = 0
  β₁ : c.β₁ ≠ 1
  β₂ : c.β₂ ≠ 1
  act : Lip c.act
  dact : Lip c.dact
  dactB : ∃ B, ∀ x, |c.dact x| ≤ B
  dl : Lip c.dl
  dl0 : c.dl 0 ≠ 0
  actNull : MeasureTheory.volume {x | c.act x = 0} = 0
  dactNull : MeasureTheory.volume {x | c.dact x = 0} = 0

/-! ### Signs as piecewise expressions -/

section Sign

variable {d : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin d → ℝ} {f : (Fin d → ℝ) → ℝ}

lemma pw_heav (hf : PW μ pt f) (h0 : μ {ω | f (pt ω) = 0} = 0) : PW μ pt fun v => heav (f v) := by
  obtain ⟨e, h1, h2, h3⟩ := hf
  refine ⟨.step e, h1, ⟨h2, ?_⟩, fun v => by simp only [PExpr.eval, h3]⟩
  simpa only [h3] using h0

lemma sign_eq_heav (x : ℝ) : Real.sign x = heav x - heav (-x) := by
  rcases lt_trichotomy x 0 with h | rfl | h
  · simp [Real.sign_of_neg h, heav, h.not_gt, neg_pos.2 h]
  · simp [heav]
  · simp [Real.sign_of_pos h, heav, h, (neg_neg_of_pos h).not_gt]

lemma pw_sign (hf : PW μ pt f) (h0 : μ {ω | f (pt ω) = 0} = 0) : PW μ pt fun v => Real.sign (f v) := by
  have hn : PW μ pt fun v => -f v := ((PW.const 0).sub hf).congr fun v => zero_sub _
  have h0' : μ {ω | -f (pt ω) = 0} = 0 := by simpa only [neg_eq_zero] using h0
  exact ((pw_heav hf h0).sub (pw_heav hn h0')).congr fun v => (sign_eq_heav _).symm

end Sign

/-! ### The kinks and the blocks of the program -/

variable (c : Cfg)

/-- The kink of h1_1: δx1_0 act'(h1_0). -/
def kH1 (u : ℕ → ℝ) : ℝ := u 4 * c.dact (u 0)

/-- The kink of v_1: ℓ'(f_0) act(h2_0). -/
def kV1 (u m : ℕ → ℝ) : ℝ := c.dl (m 3) * c.act (u 2)

lemma sgH1_eq (u : ℕ → ℝ) : sgH1 c u = u 0 - c.η * Real.sign (kH1 c u) := rfl

lemma sgV1_eq (u m : ℕ → ℝ) : sgV1 c u m = u 1 - c.η * Real.sign (kV1 c u m) := rfl

section Blocks

variable {c} (hc : SgReg c) {a : ℕ} {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {pt : Ω → Fin (a + a) → ℝ}
include hc

lemma pwb_x0 : PW μ pt fun v => c.act (rowV v 0) := (pw_rowV 0).fn hc.act

lemma pwb_D0 : PW μ pt fun v => sgD0 c (rowV v) (momV v) :=
  (((pw_momV 3).fn hc.dl).mul (pw_rowV 1)).mul ((pw_rowV 2).fn hc.dact)

lemma pwb_H1 (h : μ {ω | kH1 c (rowV (pt ω)) = 0} = 0) : PW μ pt fun v => sgH1 c (rowV v) :=
  (pw_rowV 0).sub ((PW.const c.η).mul (pw_sign ((pw_rowV 4).mul ((pw_rowV 0).fn hc.dact)) h))

lemma pwb_V1 (h : μ {ω | kV1 c (rowV (pt ω)) (momV (pt ω)) = 0} = 0) :
    PW μ pt fun v => sgV1 c (rowV v) (momV v) :=
  (pw_rowV 1).sub ((PW.const c.η).mul (pw_sign (((pw_momV 3).fn hc.dl).mul ((pw_rowV 2).fn hc.act)) h))

lemma pwb_H2 (h : μ {ω | sgD0 c (rowV (pt ω)) (momV (pt ω)) = 0} = 0) :
    PW μ pt fun v => sgH2 c (rowV v) (momV v) :=
  (pw_rowV 5).sub ((PW.const c.η).mul ((pw_sign (pwb_D0 hc) h).mul (pw_momV 5)))

lemma pwb_sx0 (h : μ {ω | c.act (rowV (pt ω) 0) = 0} = 0) : PW μ pt fun v => Real.sign (c.act (rowV v 0)) :=
  pw_sign (pwb_x0 hc) h

/-- The inputs are piecewise when the kinks they read have no atom. -/
lemma pw_sgPhi (hH1 : 5 ≤ a → μ {ω | kH1 c (rowV (pt ω)) = 0} = 0) : PW μ pt (atV (sgPhi c a)) := by
  show PW μ pt fun v => sgPhi c a (fun b => v (Fin.castAdd a b)) fun j => v (Fin.natAdd a j)
  unfold sgPhi
  split_ifs with h2 h4 h5
  · exact pwb_x0 hc
  · exact pwb_D0 hc
  · exact (pwb_H1 hc (hH1 h5.ge)).fn hc.act
  · exact PW.const 1

/-- The moments are piecewise when the kinks they read have no atom. -/
lemma pw_sgPsi (hU0 : 5 ≤ a → μ {ω | c.act (rowV (pt ω) 0) = 0} = 0)
    (hH1 : 5 ≤ a → μ {ω | kH1 c (rowV (pt ω)) = 0} = 0)
    (hV1 : 6 ≤ a → μ {ω | kV1 c (rowV (pt ω)) (momV (pt ω)) = 0} = 0)
    (hD0 : 6 ≤ a → μ {ω | sgD0 c (rowV (pt ω)) (momV (pt ω)) = 0} = 0) : PW μ pt (atV (sgPsi c a)) := by
  show PW μ pt fun v => sgPsi c a (fun b => v (Fin.castAdd a b)) fun j => v (Fin.natAdd a j)
  unfold sgPsi
  split_ifs with h3 h5 h6
  · exact (pw_rowV 1).mul ((pw_rowV 2).fn hc.act)
  · exact (pwb_sx0 hc (hU0 h5.ge)).mul ((pwb_H1 hc (hH1 h5.ge)).fn hc.act)
  · exact (pwb_V1 hc (hV1 h6.ge)).mul ((pwb_H2 hc (hD0 h6.ge)).fn hc.act)
  · exact PW.const 0

end Blocks

variable {c} (hc : SgReg c)
include hc

/-- **The sign program has well-formed piecewise nonlinearities.** -/
theorem sgWF : ProgWF (sgPhi c) (sgPsi c) :=
  ⟨fun _ => pw_sgPhi hc fun _ => rfl, fun _ => pw_sgPsi hc (fun _ => rfl) (fun _ => rfl) (fun _ => rfl) fun _ => rfl⟩

lemma measurable_sgPhi (a : ℕ) (m : Fin a → ℝ) : Measurable (sgPhi c a m) := by
  have h := measurable_pwFun (pwf_eφ0 (sgWF hc)) a m
  rwa [pwFun_eφ0] at h

omit hc

/-! ### The limit -/

/-- The limit parameters of stage k. -/
abbrev sgTh (c : Cfg) (k : ℕ) : GenX.ParG k := GenX.thetaStarG (aMat 1) aTr (fun _ => 1) (sgPhi c) (sgPsi c) (K 1) k

/-- The limit row map of stage k. -/
abbrev sgZG (c : Cfg) (k : ℕ) (ξ : Fin k → ℝ) : Fin k → ℝ := GenX.zG (aMat 1) aTr (fun _ => 1) (sgPhi c) k (sgTh c k) ξ

/-- The limit row (horizon K 1 = 7), by index. -/
abbrev sgU (c : Cfg) (ξ : Fin (K 1) → ℝ) : ℕ → ℝ := uS (aMat 1) aTr (fun _ => 1) (sgPhi c) (sgPsi c) (K 1) ξ

/-- The limit moments, by index. -/
abbrev sgM (c : Cfg) : ℕ → ℝ := mS (aMat 1) aTr (fun _ => 1) (sgPhi c) (sgPsi c) (K 1)

/-- h1_0, v_0, h2_0 (W x1_0) and δx1_0 (Wᵀ δh2_0) are first uses of their class. -/
lemma sg_first {k : ℕ} (hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 4) : ∀ t < k, cls (aMat 1) aTr t ≠ cls (aMat 1) aTr k := by
  intro t ht h
  have h' := congrArg Fin.val h
  rcases hk with rfl | rfl | rfl | rfl <;> interval_cases t <;> simp [cls, aMat, aTr, IsW, K] at h'

/-- The limit pivot of a first use, read at any later stage, is nonzero when its gram entry is positive. -/
lemma sg_piv {k m : ℕ} (hkm : k < m) (hk : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 4)
    (hg : 0 < GenX.gramG (aMat 1) aTr (fun _ => 1) (sgPhi c) k (sgTh c k) k k) : GenX.pg (sgTh c m) 0 k k ≠ 0 := by
  rw [GenX.pivotStar_first _ _ _ _ _ hkm (sg_first hk)]
  exact (Real.sqrt_pos.2 hg).ne'

include hc

/-- Null zero sets along a coordinate with a nonzero pivot. -/
lemma sg_null {m : ℕ} (θ : GenX.ParG m) (j : Fin m) (hp : GenX.pg θ 0 j j ≠ 0) {g : ℝ → ℝ} (hg : Measurable g)
    (hN : volume {x | g x = 0} = 0) :
    stdPi m {ξ | g (GenX.zG (aMat 1) aTr (fun _ => 1) (sgPhi c) m θ ξ j) = 0} = 0 :=
  zG_noAtom _ _ _ _ (measurable_sgPhi hc) θ j hp (hg (measurableSet_singleton 0)) hN

lemma sg_null_id {m : ℕ} (θ : GenX.ParG m) (j : Fin m) (hp : GenX.pg θ 0 j j ≠ 0) :
    stdPi m {ξ | GenX.zG (aMat 1) aTr (fun _ => 1) (sgPhi c) m θ ξ j = 0} = 0 :=
  sg_null hc θ j hp (g := id) measurable_id (by simp)

omit hc in
lemma null_mul {k : ℕ} {f g : (Fin k → ℝ) → ℝ} (hf : stdPi k {ξ | f ξ = 0} = 0) (hg : stdPi k {ξ | g ξ = 0} = 0) :
    stdPi k {ξ | f ξ * g ξ = 0} = 0 :=
  measure_mono_null (fun _ hξ => mul_eq_zero.1 hξ) (measure_union_null hf hg)

omit hc in
/-- A square with a.s. nonzero base has a positive expectation. -/
lemma integral_sq_pos {k : ℕ} {f : (Fin k → ℝ) → ℝ} (hf : PB f) (h0 : stdPi k {ξ | f ξ = 0} = 0) :
    0 < ∫ ξ, f ξ * f ξ ∂(stdPi k) := by
  rw [integral_pos_iff_support_of_nonneg (fun ξ => mul_self_nonneg _) (PB.integrable_mul hf hf)]
  have hs : Function.support (fun ξ => f ξ * f ξ) = {ξ | f ξ = 0}ᶜ := by
    ext ξ
    simp
  rw [hs, pos_iff_ne_zero]
  intro h
  have := measure_union_null h0 h
  rw [Set.union_compl_self, measure_univ] at this
  exact one_ne_zero this

lemma pb_sgInp {k : ℕ} (θ : GenX.ParG k) :
    PB fun ξ => GenX.inpM (fun _ => 1) (sgPhi c) θ k k (GenX.zG (aMat 1) aTr (fun _ => 1) (sgPhi c) k θ ξ) := by
  have h := pb_inp (fun _ => 1) (pwf_eφ0 (sgWF hc)) θ
    (fun j => pb_stG (aMat 1) aTr (fun _ => 1) (pwf_eφ0 (sgWF hc)) k θ j 0) k
  rw [pwFun_eφ0] at h
  exact h

omit hc in
/-- The stage-k input of instruction k. -/
lemma sgInp_eq {k : ℕ} (θ : GenX.ParG k) (u : Fin k → ℝ) :
    GenX.inpM (fun _ => 1) (sgPhi c) θ k k u = sgPhi c k (fun b => GenX.pg θ 4 b b) u := by
  simp only [GenX.inpM, dite_eq_left le_rfl, one_mul, Fin.castLE_refl]

omit hc in
lemma gram_one {k : ℕ} (hk : k = 0 ∨ k = 1) : 0 < GenX.gramG (aMat 1) aTr (fun _ => 1) (sgPhi c) k (sgTh c k) k k := by
  unfold GenX.gramG
  simp only [sgInp_eq, sgPhi]
  rcases hk with rfl | rfl <;> simp

omit hc in
/-- The first-use coordinates are their pivot times their own Gaussian coordinate. -/
lemma sgZG_first {m k : ℕ} (hk : k = 0 ∨ k = 1 ∨ k = 2) (hm : k < m) (ξ : Fin m → ℝ) :
    sgZG c m ξ ⟨k, hm⟩ = GenX.pg (sgTh c m) 0 k k * ξ ⟨k, hm⟩ := by
  refine GenX.zG_first_use (aMat 1) aTr (fun _ => 1) (sgPhi c) (fun s hs h => ?_) m hm _ ξ
  have h' := congrArg Fin.val h
  rcases hk with rfl | rfl | rfl <;> interval_cases s <;> simp [aMat, IsW, K] at h'

omit hc in
lemma sgPsi3 (m u : Fin 3 → ℝ) : sgPsi c 3 m u = u 1 * c.act (u 2) := by
  simp [sgPsi, eg]

/-- **f*_0 = 0**: the limit output at init is E[v*_0 act(h2*_0)], odd in v*_0. -/
lemma sg_f0 : sgM c 3 = 0 := by
  show GenX.pg (sgTh c (K 1)) 4 3 3 = 0
  rw [GenX.pg_star4_eq _ _ _ _ _ (by norm_num [K])]
  unfold GenX.momStar
  simp only [sgPsi3]
  have e1 : ∀ ξ : Fin 3 → ℝ, sgZG c 3 ξ 1 = GenX.pg (sgTh c 3) 0 1 1 * ξ 1 :=
    fun ξ => sgZG_first (c := c) (k := 1) (by norm_num) (by norm_num) ξ
  have e2 : ∀ ξ : Fin 3 → ℝ, sgZG c 3 ξ 2 = GenX.pg (sgTh c 3) 0 2 2 * ξ 2 :=
    fun ξ => sgZG_first (c := c) (k := 2) (by norm_num) (by norm_num) ξ
  simp only [sgZG, sgTh] at e1 e2
  simp only [e1, e2]
  refine integral_odd_zero {⟨1, by norm_num⟩} ((continuous_const.mul (continuous_apply _)).mul
    (hc.act.continuous.comp (continuous_const.mul (continuous_apply _)))) fun v => ?_
  simp [flipA]

lemma sg_dl {k : ℕ} (hk : 3 < k) : c.dl (GenX.pg (sgTh c k) 4 3 3) ≠ 0 := by
  have h : GenX.pg (sgTh c k) 4 3 3 = sgM c 3 := by
    rw [GenX.pg_star4_eq _ _ _ _ _ hk]
    exact (GenX.pg_star4_eq _ _ _ _ _ (by norm_num [K])).symm
  rw [h, sg_f0 hc]
  exact hc.dl0

omit hc in
lemma sg_piv01 {m k : ℕ} (hk : k = 0 ∨ k = 1) (hm : k < m) : GenX.pg (sgTh c m) 0 k k ≠ 0 :=
  sg_piv hm (by rcases hk with rfl | rfl <;> simp) (gram_one hk)

lemma gram_two : 0 < GenX.gramG (aMat 1) aTr (fun _ => 1) (sgPhi c) 2 (sgTh c 2) 2 2 := by
  unfold GenX.gramG
  refine integral_sq_pos (pb_sgInp hc _) ?_
  simp only [sgInp_eq, sgPhi, ite_true]
  exact sg_null hc _ ⟨0, by norm_num⟩ (sg_piv01 (Or.inl rfl) (by norm_num)) hc.act.continuous.measurable
    hc.actNull

lemma sg_piv2 {m : ℕ} (hm : 2 < m) : GenX.pg (sgTh c m) 0 2 2 ≠ 0 :=
  sg_piv hm (by simp) (gram_two hc)

lemma gram_four : 0 < GenX.gramG (aMat 1) aTr (fun _ => 1) (sgPhi c) 4 (sgTh c 4) 4 4 := by
  unfold GenX.gramG
  refine integral_sq_pos (pb_sgInp hc _) ?_
  simp only [sgInp_eq, sgPhi, show (4 : ℕ) ≠ 2 by norm_num, ite_false, ite_true, sgD0]
  refine null_mul (null_mul ?_ ?_) ?_
  · simp only [eg, dite_eq_left (show 3 < 4 by norm_num)]
    simp [sg_dl hc (show 3 < 4 by norm_num)]
  · exact sg_null_id hc _ ⟨1, by norm_num⟩ (sg_piv01 (Or.inr rfl) (by norm_num))
  · exact sg_null hc _ ⟨2, by norm_num⟩ (sg_piv2 hc (by norm_num)) hc.dact.continuous.measurable hc.dactNull

lemma sg_piv4 {m : ℕ} (hm : 4 < m) : GenX.pg (sgTh c m) 0 4 4 ≠ 0 :=
  sg_piv hm (by simp) (gram_four hc)

/-! ### No kink atom at the horizon -/

omit hc in
lemma sgU_eq (ξ : Fin (K 1) → ℝ) {j : ℕ} (hj : j < K 1) : sgU c ξ j = sgZG c (K 1) ξ ⟨j, hj⟩ := by
  simp only [eg, dite_eq_left hj]

/-- Null zero sets along a horizon coordinate with a nonzero pivot. -/
lemma nullK (j : ℕ) (hj : j < K 1) (hp : GenX.pg (sgTh c (K 1)) 0 j j ≠ 0) {g : ℝ → ℝ} (hg : Measurable g)
    (hN : volume {x | g x = 0} = 0) : stdPi (K 1) {ξ | g (sgU c ξ j) = 0} = 0 := by
  simp only [sgU_eq (c := c) _ hj]
  exact sg_null hc _ ⟨j, hj⟩ hp hg hN

lemma nullK_id (j : ℕ) (hj : j < K 1) (hp : GenX.pg (sgTh c (K 1)) 0 j j ≠ 0) :
    stdPi (K 1) {ξ | sgU c ξ j = 0} = 0 :=
  nullK hc j hj hp (g := id) measurable_id (by simp)

lemma null_U0 : stdPi (K 1) {ξ | c.act (sgU c ξ 0) = 0} = 0 :=
  nullK hc 0 (by norm_num [K]) (sg_piv01 (Or.inl rfl) (by norm_num [K])) hc.act.continuous.measurable
    hc.actNull

lemma null_H1 : stdPi (K 1) {ξ | kH1 c (sgU c ξ) = 0} = 0 :=
  null_mul (nullK_id hc 4 (by norm_num [K]) (sg_piv4 hc (by norm_num [K])))
    (nullK hc 0 (by norm_num [K]) (sg_piv01 (Or.inl rfl) (by norm_num [K]))
      hc.dact.continuous.measurable hc.dactNull)

lemma dl_f0 : c.dl (sgM c 3) ≠ 0 := by
  rw [sg_f0 hc]
  exact hc.dl0

lemma null_V1 : stdPi (K 1) {ξ | kV1 c (sgU c ξ) (sgM c) = 0} = 0 := by
  simp only [kV1, mul_eq_zero, dl_f0 hc, false_or]
  exact nullK hc 2 (by norm_num [K]) (sg_piv2 hc (by norm_num [K])) hc.act.continuous.measurable
    hc.actNull

lemma null_D0 : stdPi (K 1) {ξ | sgD0 c (sgU c ξ) (sgM c) = 0} = 0 := by
  refine measure_mono_null (fun ξ (hξ : sgD0 c (sgU c ξ) (sgM c) = 0) => ?_) (null_mul
    (f := fun ξ => sgU c ξ 1) (g := fun ξ => c.dact (sgU c ξ 2)) ?_ ?_)
  · rw [sgD0, mul_assoc] at hξ
    exact (mul_eq_zero.1 hξ).resolve_left (dl_f0 hc)
  · exact nullK_id hc 1 (by norm_num [K]) (sg_piv01 (Or.inr rfl) (by norm_num [K]))
  · exact nullK hc 2 (by norm_num [K]) (sg_piv2 hc (by norm_num [K])) hc.dact.continuous.measurable
      hc.dactNull

/-! ### The stage-a limit point reads the limit row -/

/-- The stage-a limit point, read off the horizon row. -/
abbrev sgPt (c : Cfg) (a : ℕ) (ha : a ≤ K 1) : (Fin (K 1) → ℝ) → Fin (a + a) → ℝ :=
  topPt (aMat 1) aTr (fun _ => 1) (sgPhi c) (sgPsi c) (K 1) a ha

omit hc

lemma row_pt {a : ℕ} (ha : a ≤ K 1) (ξ : Fin (K 1) → ℝ) {b : ℕ} (hb : b < a) : rowV (sgPt c a ha ξ) b = sgU c ξ b :=
  rowV_topPt_lt _ _ _ _ _ _ ha hb ξ

lemma mom_pt {a : ℕ} (ha : a ≤ K 1) (ξ : Fin (K 1) → ℝ) {b : ℕ} (hb : b < a) : momV (sgPt c a ha ξ) b = sgM c b :=
  momV_topPt_lt _ _ _ _ _ _ ha hb ξ

include hc

lemma nullPt_U0 {a : ℕ} (ha : a ≤ K 1) (h5 : 5 ≤ a) :
    stdPi (K 1) {ξ | c.act (rowV (sgPt c a ha ξ) 0) = 0} = 0 := by
  simpa only [row_pt ha _ (show 0 < a by omega)] using null_U0 hc

lemma nullPt_H1 {a : ℕ} (ha : a ≤ K 1) (h5 : 5 ≤ a) : stdPi (K 1) {ξ | kH1 c (rowV (sgPt c a ha ξ)) = 0} = 0 := by
  simpa only [kH1, row_pt ha _ (show 0 < a by omega), row_pt ha _ (show 4 < a by omega)] using null_H1 hc

lemma nullPt_V1 {a : ℕ} (ha : a ≤ K 1) (h4 : 4 ≤ a) :
    stdPi (K 1) {ξ | kV1 c (rowV (sgPt c a ha ξ)) (momV (sgPt c a ha ξ)) = 0} = 0 := by
  simpa only [kV1, row_pt ha _ (show 2 < a by omega), mom_pt ha _ (show 3 < a by omega)] using null_V1 hc

lemma nullPt_D0 {a : ℕ} (ha : a ≤ K 1) (h4 : 4 ≤ a) :
    stdPi (K 1) {ξ | sgD0 c (rowV (sgPt c a ha ξ)) (momV (sgPt c a ha ξ)) = 0} = 0 := by
  simpa only [sgD0, row_pt ha _ (show 1 < a by omega), row_pt ha _ (show 2 < a by omega),
    mom_pt ha _ (show 3 < a by omega)] using null_D0 hc

/-- **The sign program is piecewise up to its horizon**: no kink has an atom in the limit. -/
theorem sgPW : ProgPW (aMat 1) aTr (fun _ => 1) (sgPhi c) (sgPsi c) (K 1) where
  toProgWF := sgWF hc
  phi a ha := pw_sgPhi hc fun h5 => nullPt_H1 hc ha.le h5
  psi b hb := pw_sgPsi hc (fun h5 => nullPt_U0 hc hb h5) (fun h5 => nullPt_H1 hc hb h5)
    (fun h6 => nullPt_V1 hc hb (by omega)) fun h6 => nullPt_D0 hc hb (by omega)

end TensorEngine.Programs.AdamMlp
