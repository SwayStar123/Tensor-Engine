/- The limit row map as a calculus on L²(γ): stage independence, the revealed-column recursion of a G-var, and the
   decomposition Z_k = Ẑ_k + Σ_(t<k, opposite class) E[ξ_t x̃^k] dir_t (no pivot hypothesis).

   Everything is stated for the limit parameters `thetaStarG` of a NETSOR⊤+ program. Notation (stage u ≥ k + 1,
   ξ ~ N(0, I_u)): Z_k = `zG` the G-var coordinate, dir_k = `sg (stG ..) 1 k` the Gram-Schmidt direction, x̃^k the
   input of instruction k (`inpM`), L = `pg θ 0` the Cholesky factor of the inputs' Gram matrix within a class.

   * `restrP_thetaStarG`, `zG_stage`, `sg_stage`: the stage-v limit row map read on the first u coordinates is the
     stage-u one; `integral_stage`: so are integrals.
   * `zG_rec`: Z_k = Σ_(s<k, same class) L_ks γ_s + L_kk ξ_k + Σ_(t<k, opposite class) c_kt dir_t, with the revealed
     column γ_s = λ_s (L_ss ξ_s + Σ_(t<s, opposite class) c_st dir_t).
   * `zG_decomp` (the key identity): Z_k = Ẑ_k + Σ_(t<k, opposite class) E[ξ_t x̃^k] dir_t, Ẑ_k = Σ_(s ≤ k, same class)
     L_ks ξ_s. The coefficient is the covariance of ξ_t with the WHOLE input x̃^k (not the residual): the terms of the
     earlier uses of the class collapse because L_ks λ_s r_s = L_ks dir_s and x̃^k = res_k + Σ_s L_ks dir_s. It needs no
     nonzero pivot: a use with a zero pivot has L_ks = 0 below it and dir_s = 0. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MPivot

set_option linter.deprecated false
set_option linter.unusedVariables false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-! ### Stage independence -/

lemma restrP_thetaStarG {K u v : ℕ} (huv : u ≤ v) :
    restrP huv (thetaStarG mat tr σ φ ψ K v) = thetaStarG mat tr σ φ ψ K u := by
  funext a b q
  have h := pg_thetaStarGM_stage mat tr σ φ ψ huv q a.isLt b.isLt (K := K)
  have h1 := pg_restrP huv (thetaStarG mat tr σ φ ψ K v) q a.isLt b.isLt
  have h2 : pg (restrP huv (thetaStarG mat tr σ φ ψ K v)) q a b = restrP huv (thetaStarG mat tr σ φ ψ K v) a b q := by
    unfold pg
    rw [dif_pos a.isLt, dif_pos b.isLt]
  have h3 : pg (thetaStarG mat tr σ φ ψ K u) q a b = thetaStarG mat tr σ φ ψ K u a b q := by
    unfold pg
    rw [dif_pos a.isLt, dif_pos b.isLt]
  rw [← h2, ← h3, h1, h]

lemma stG_stage {K u v : ℕ} (huv : u ≤ v) (ξ : Fin v → ℝ) (c : Fin u) (q : Fin 2) :
    stG mat tr σ φ v (thetaStarG mat tr σ φ ψ K v) ξ (Fin.castLE huv c) q
      = stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) (fun i => ξ (Fin.castLE huv i)) c q := by
  rw [stG_castLE mat tr σ φ v huv _ ξ c, restrP_thetaStarG mat tr σ φ ψ huv]

lemma zG_stage {K u v : ℕ} (huv : u ≤ v) (ξ : Fin v → ℝ) (c : Fin u) :
    zG mat tr σ φ v (thetaStarG mat tr σ φ ψ K v) ξ (Fin.castLE huv c)
      = zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) (fun i => ξ (Fin.castLE huv i)) c :=
  stG_stage mat tr σ φ ψ huv ξ c 0

/-! ### The revealed-column recursion of a G-var -/

lemma sg_stG_lt {u s : ℕ} (hs : s < u) (θ : ParG u) (ξ : Fin u → ℝ) (t : ℕ) (ht : t < s) (q : Fin 2) :
    sg (stG mat tr σ φ s (restP (restrP (Nat.succ_le_of_lt hs) θ))
        (Fin.init (fun i => ξ (Fin.castLE (Nat.succ_le_of_lt hs) i)))) q t
      = sg (stG mat tr σ φ u θ ξ) q t := by
  rw [sg_of_lt _ q ⟨t, ht⟩, sg, dif_pos (ht.trans hs), stG_lt_eq mat tr σ φ hs θ ξ ⟨t, ht⟩ q]

lemma eg_castLE_stage {u k : ℕ} (h : k + 1 ≤ u) (ξ : Fin u → ℝ) {s : ℕ} (hs : s < k + 1) :
    eg (fun i : Fin (k + 1) => ξ (Fin.castLE h i)) s = eg ξ s := by
  unfold eg
  rw [dif_pos hs, dif_pos (hs.trans_le h)]
  rfl

/-- **The G-var of instruction k from the earlier directions** (any parameters). -/
lemma zG_rec {u k : ℕ} (hk : k < u) (θ : ParG u) (ξ : Fin u → ℝ) :
    zG mat tr σ φ u θ ξ ⟨k, hk⟩
      = (∑ s : Fin k, if cls mat tr s = cls mat tr k then
            pg θ 0 k s * gamRow mat tr θ (stG mat tr σ φ u θ ξ) (eg ξ) s else 0)
        + pg θ 0 k k * aRow mat tr θ (stG mat tr σ φ u θ ξ) (eg ξ) k
        + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
            pg θ 2 k t * sg (stG mat tr σ φ u θ ξ) 1 t else 0 := by
  have h : k + 1 ≤ u := Nat.succ_le_of_lt hk
  set θ' := restrP h θ with hθ'
  set e' : Fin (k + 1) → ℝ := fun i => ξ (Fin.castLE h i) with he'
  set S := stG mat tr σ φ k (restP θ') (Fin.init e') with hS
  have h1 : zG mat tr σ φ u θ ξ ⟨k, hk⟩ = newG mat tr θ' S (eg e') := by
    unfold zG
    have hc : (⟨k, hk⟩ : Fin u) = Fin.castLE h (Fin.last k) := rfl
    rw [hc, stG_castLE]
    simp only [stG, Fin.snoc_last]
    rfl
  have hpg : ∀ (q : Fin 5) {s t : ℕ}, s < k + 1 → t < k + 1 → pg θ' q s t = pg θ q s t :=
    fun q s t hs ht => pg_restrP h θ q hs ht
  have hsg : ∀ t < k, sg S 1 t = sg (stG mat tr σ φ u θ ξ) 1 t := fun t ht =>
    sg_stG_lt mat tr σ φ hk θ ξ t ht 1
  rw [h1]
  unfold newG
  have hgam : ∀ s : Fin k, gamRow mat tr θ' S (eg e') s = gamRow mat tr θ (stG mat tr σ φ u θ ξ) (eg ξ) s := by
    intro s
    refine gamRow_congr mat tr (fun t ht q => ?_) (fun t ht => hsg t (ht.trans s.isLt))
      (eg_castLE_stage h ξ (s.isLt.trans (Nat.lt_succ_self k)) ▸ rfl)
    exact hpg q (s.isLt.trans (Nat.lt_succ_self k)) (lt_of_le_of_lt ht (s.isLt.trans (Nat.lt_succ_self k)))
  have har : aRow mat tr θ' S (eg e') k = aRow mat tr θ (stG mat tr σ φ u θ ξ) (eg ξ) k :=
    aRow_congr mat tr (fun t ht => hpg 1 (Nat.lt_succ_self k) (ht.trans (Nat.lt_succ_self k)))
      (fun t ht => hsg t ht) (eg_castLE_stage h ξ (Nat.lt_succ_self k))
  rw [har]
  have hA : (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ' 0 k s * gamRow mat tr θ' S (eg e') s else 0)
      = ∑ s : Fin k, if cls mat tr s = cls mat tr k then
          pg θ 0 k s * gamRow mat tr θ (stG mat tr σ φ u θ ξ) (eg ξ) s else 0 := by
    refine Finset.sum_congr rfl fun s _ => ?_
    rw [hgam s, hpg 0 (Nat.lt_succ_self k) (s.isLt.trans (Nat.lt_succ_self k))]
  have hC : (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ' 2 k t * sg S 1 t else 0)
      = ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
          pg θ 2 k t * sg (stG mat tr σ φ u θ ξ) 1 t else 0 := by
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [hpg 2 (Nat.lt_succ_self k) (t.isLt.trans (Nat.lt_succ_self k)), hsg t t.isLt]
  rw [hA, hC, hpg 0 (Nat.lt_succ_self k) (Nat.lt_succ_self k)]

/-! ### The limit parameters: triangularity, λ, and the integral over an earlier stage -/

/-- The limit parameters are lower triangular: nothing above the diagonal. -/
lemma pg_star_pad {K : ℕ} (q : Fin 5) :
    ∀ (u s t : ℕ), s < t → pg (thetaStarG mat tr σ φ ψ K u) q s t = 0
  | 0, s, t, _ => by simp [pg]
  | u + 1, s, t, hst => by
      show pg (growP (thetaStarG mat tr σ φ ψ K u) _) q s t = 0
      by_cases ht : t < u
      · rw [pg_growP_old _ _ q (hst.trans ht) ht]
        exact pg_star_pad q u s t hst
      · by_cases htu : t = u
        · subst htu
          exact pg_growP_pad _ _ q hst
        · unfold pg
          split_ifs with h1 h2 <;> first | rfl | omega

lemma cls_ne_opp (k : ℕ) : cls mat tr k ≠ oppClass mat tr k := by
  intro h
  exact ((cls_eq_opp_iff mat tr).1 h).2 rfl

/-- The slot-2 entry (Ż coefficient) of the limit parameters vanishes on and above the diagonal. -/
lemma pg_star_two_ge {K : ℕ} (u s t : ℕ) (hst : s ≤ t) : pg (thetaStarG mat tr σ φ ψ K u) 2 s t = 0 := by
  rcases hst.lt_or_eq with h | rfl
  · exact pg_star_pad mat tr σ φ ψ 2 u s t h
  · by_cases hs : s < u
    · rw [pg_thetaStarGM_stage mat tr σ φ ψ (Nat.succ_le_of_lt hs) 2 (Nat.lt_succ_self s) (Nat.lt_succ_self s)]
      show pg (growP (thetaStarG mat tr σ φ ψ K s) _) 2 s s = 0
      rw [pg_growP_new _ _ 2 (Nat.lt_succ_self s)]
      show (if cls mat tr s = oppClass mat tr s then _ else 0) = 0
      rw [if_neg (cls_ne_opp mat tr s)]
    · unfold pg
      rw [dif_neg hs]

/-! ### The restriction to the first coordinates -/

/-- The first s coordinates of a row. -/
def restrRow {u s : ℕ} (h : s ≤ u) (ζ : Fin u → ℝ) : Fin s → ℝ := fun i => ζ (Fin.castLE h i)

lemma measurable_restrRow {u s : ℕ} (h : s ≤ u) : Measurable (restrRow h) :=
  measurable_pi_iff.2 fun _ => measurable_pi_apply _

lemma stdPi_map_restr : ∀ {s u : ℕ} (h : s ≤ u), (stdPi u).map (restrRow h) = stdPi s := by
  intro s u h
  induction u, h using Nat.le_induction with
  | base =>
      have : restrRow (le_refl s) = id := rfl
      rw [this, Measure.map_id]
  | succ u hsu ih =>
      have : restrRow (hsu.trans (Nat.le_succ u)) = restrRow hsu ∘ (fun ζ : Fin (u + 1) → ℝ => Fin.init ζ) := rfl
      rw [this, ← Measure.map_map (measurable_restrRow hsu) (measurable_init u), stdPi_map_init u, ih]

/-- Integrals of functions of the first s coordinates over a longer stage. -/
lemma integral_restr {s u : ℕ} (h : s ≤ u) {F : (Fin s → ℝ) → ℝ} (hF : Continuous F) :
    ∫ ζ, F (restrRow h ζ) ∂(stdPi u) = ∫ ξ, F ξ ∂(stdPi s) := by
  have := integral_map (μ := stdPi u) (φ := restrRow h) (measurable_restrRow h).aemeasurable
    (f := F) hF.aestronglyMeasurable
  rw [stdPi_map_restr h] at this
  exact this.symm

/-- The Gram-Schmidt residual of the input of s as a function of the stage-u row. -/
def resU (K u s : ℕ) (ζ : Fin u → ℝ) : ℝ :=
  inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ)
    - ∑ v : Fin s, if cls mat tr v = cls mat tr s then
        pg (thetaStarG mat tr σ φ ψ K u) 0 s v
          * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ) 1 v else 0

variable (hφ : JointPL φ)
include hφ

/-- λ_s of the limit parameters. -/
lemma pg_star_lam {K u s : ℕ} (hs : s < u) :
    pg (thetaStarG mat tr σ φ ψ K u) 3 s s
      = if usedLater mat K s then (pg (thetaStarG mat tr σ φ ψ K u) 0 s s)⁻¹ else 0 := by
  rw [pg_star_chol mat tr σ ψ (GramCont.of_jointPL hφ) hs le_rfl,
    pg_thetaStarGM_stage mat tr σ φ ψ (Nat.succ_le_of_lt hs) 3 (Nat.lt_succ_self s) (Nat.lt_succ_self s)]
  show pg (growP (thetaStarG mat tr σ φ ψ K s) _) 3 s s = _
  rw [pg_growP_new _ _ 3 (Nat.lt_succ_self s)]
  show (if s = s ∧ usedLater mat K s then
    (cholRec (cls mat tr) (gramG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s)) s s)⁻¹ else 0) = _
  by_cases hl : usedLater mat K s
  · rw [if_pos ⟨rfl, hl⟩, if_pos hl]
    congr 1
    exact cholRec_congr (cls mat tr) s (fun c d hc hd => (gramGM_stage mat tr σ (GramCont.of_jointPL hφ) hs.le hc hd).symm) s
  · rw [if_neg (fun h => hl h.2), if_neg hl]

/-- A zero pivot kills the column below it. -/
lemma pg_star_zero_below {K u k s : ℕ} (hk : k < u) (hsk : s < k) (hc : cls mat tr s = cls mat tr k)
    (h0 : pg (thetaStarG mat tr σ φ ψ K u) 0 s s = 0) : pg (thetaStarG mat tr σ φ ψ K u) 0 k s = 0 := by
  rw [pg_star_chol mat tr σ ψ (GramCont.of_jointPL hφ) hk hsk.le]
  rw [pg_star_chol mat tr σ ψ (GramCont.of_jointPL hφ) (hsk.trans hk) le_rfl] at h0
  have hmk : cls mat tr s = cls mat tr k := hc
  rw [cholRec_lt_same (cls mat tr) _ hsk hmk, h0, div_zero]


/-! ### The Gram-Schmidt residual at stage u and the Ż coefficients as covariances -/

lemma locPL_resU (K u s : ℕ) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (resU mat tr σ φ ψ K u s) L p := by
  set θs := thetaStarG mat tr σ φ ψ K u
  have h : LocPL (fun (θ : ParG u) ζ => inpM σ φ θ u s (zG mat tr σ φ u θ ζ)
      - ∑ v : Fin s, if cls mat tr v = cls mat tr s then pg θs 0 s v * sg (stG mat tr σ φ u θ ζ) 1 v else 0) θs :=
    (locPL_inp_zGM mat tr σ φ hφ θs s).sub (LocPL.finset_sum _ fun v _ =>
      LocPL.ite_const _ ((LocPL.const _).mul (locPL_sg (locPL_stGM mat tr σ φ hφ u θs) 1 v)))
  exact h.pl_at

/-- dir_s = λ_s res_s. -/
lemma sg_eq_lam_resU {K u s : ℕ} (hs : s < u) (ζ : Fin u → ℝ) :
    sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ) 1 s
      = pg (thetaStarG mat tr σ φ ψ K u) 3 s s * resU mat tr σ φ ψ K u s ζ :=
  sg_dir_rec mat tr σ φ hs _ ζ

/-- The residual of s does not depend on the row coordinates j ≥ s. -/
lemma resU_update {K u s : ℕ} (j : Fin u) (hj : s ≤ j) (ζ : Fin u → ℝ) (x : ℝ) :
    resU mat tr σ φ ψ K u s (Function.update ζ j x) = resU mat tr σ φ ψ K u s ζ := by
  unfold resU
  have hz : ∀ c : Fin u, (c : ℕ) < s → zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) (Function.update ζ j x) c
      = zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ c := fun c hc =>
    stG_update_lt mat tr σ φ _ ζ j x c (by rw [Fin.lt_def]; omega) 0
  have hi : inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s
        (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) (Function.update ζ j x))
      = inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ) := by
    unfold inpM
    by_cases h : s ≤ u
    · rw [dif_pos h, dif_pos h]
      congr 2
      funext c
      exact hz _ c.isLt
    · rw [dif_neg h, dif_neg h]
  rw [hi]
  congr 1
  refine Finset.sum_congr rfl fun v _ => ?_
  split_ifs with hc
  · congr 1
    have hvu : (v : ℕ) < u := lt_of_lt_of_le v.isLt (hj.trans j.isLt.le)
    rw [sg, sg, dif_pos hvu, dif_pos hvu]
    exact stG_update_lt mat tr σ φ _ ζ j x ⟨v, hvu⟩ (by rw [Fin.lt_def]; have := v.isLt; simp only; omega) 1
  · rfl


omit hφ in
lemma eg_fin {u : ℕ} (ζ : Fin u → ℝ) {t : ℕ} (ht : t < u) : eg ζ t = ζ ⟨t, ht⟩ := by
  simp only [eg, dif_pos ht]

omit hφ in
lemma inpM_stage {K u s : ℕ} (hsu : s ≤ u) (ζ : Fin u → ℝ) :
    inpM σ φ (thetaStarG mat tr σ φ ψ K u) u s (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ)
      = inpM σ φ (thetaStarG mat tr σ φ ψ K s) s s
          (zG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s) (restrRow hsu ζ)) := by
  unfold inpM
  rw [dif_pos hsu, dif_pos le_rfl]
  congr 2
  · funext b
    exact pg_thetaStarGM_stage mat tr σ φ ψ hsu 4 b.isLt b.isLt
  · funext c
    exact zG_stage mat tr σ φ ψ hsu ζ c

/-- The stage-u residual is the stage-s residual of the first s coordinates. -/
lemma resU_eq_resStar {K u s : ℕ} (hs : s < u) (ζ : Fin u → ℝ) :
    resU mat tr σ φ ψ K u s ζ = resStar mat tr σ φ ψ K s (restrRow hs.le ζ) := by
  unfold resU resStar
  rw [inpM_stage mat tr σ φ ψ hs.le ζ]
  congr 1
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [pg_star_chol mat tr σ ψ (GramCont.of_jointPL hφ) hs v.isLt.le]
  have h1 : sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ) 1 v
      = sg (stG mat tr σ φ s (thetaStarG mat tr σ φ ψ K s) (restrRow hs.le ζ)) 1 v := by
    rw [sg, sg, dif_pos (v.isLt.trans hs), dif_pos v.isLt]
    exact stG_stage mat tr σ φ ψ hs.le ζ v 1
  rw [h1]
  rw [cholRec_congr (cls mat tr) s (fun c d hc hd => gramGM_stage mat tr σ (GramCont.of_jointPL hφ) hs.le hc hd) v]

/-- **The Ż coefficient is a covariance at any later stage**: c_st = E[ξ_t res_s]. -/
lemma pg_star_two_eq_cov {K u s t : ℕ} (hs : s < u) (hts : t < s) (hc : cls mat tr t = oppClass mat tr s) :
    pg (thetaStarG mat tr σ φ ψ K u) 2 s t
      = ∫ ζ, eg ζ t * resU mat tr σ φ ψ K u s ζ ∂(stdPi u) := by
  rw [pg_thetaStarGM_stage mat tr σ φ ψ (Nat.succ_le_of_lt hs) 2 (Nat.lt_succ_self s) (hts.trans (Nat.lt_succ_self s))]
  have h := zdotStar_eq_cov mat tr σ ψ hφ (K := K) hts hc
  rw [h]
  obtain ⟨L, p, hpl⟩ := locPL_resStar mat tr σ ψ hφ K s
  have hcont : Continuous fun ξ : Fin s → ℝ => ξ ⟨t, hts⟩ * resStar mat tr σ φ ψ K s ξ :=
    (continuous_apply _).mul hpl.continuous
  rw [← integral_restr hs.le hcont]
  congr 1
  funext ζ
  rw [resU_eq_resStar mat tr σ φ ψ hφ hs ζ, eg_fin ζ (hts.trans hs)]
  rfl

/-- ∫ ξ_t dir_s = λ_s c_st for t of the opposite class (including t ≥ s, where both vanish). -/
lemma int_dir {K u s t : ℕ} (hs : s < u) (ht : t < u) (hc : cls mat tr t = oppClass mat tr s) :
    ∫ ζ, eg ζ t * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ) 1 s ∂(stdPi u)
      = pg (thetaStarG mat tr σ φ ψ K u) 3 s s * pg (thetaStarG mat tr σ φ ψ K u) 2 s t := by
  have h1 : ∀ ζ : Fin u → ℝ, eg ζ t * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ) 1 s
      = pg (thetaStarG mat tr σ φ ψ K u) 3 s s * (eg ζ t * resU mat tr σ φ ψ K u s ζ) := by
    intro ζ
    rw [sg_eq_lam_resU mat tr σ φ ψ hφ hs ζ]
    ring
  simp_rw [h1]
  rw [integral_const_mul]
  congr 1
  by_cases hts : t < s
  · exact (pg_star_two_eq_cov mat tr σ φ ψ hφ hs hts hc).symm
  · rw [pg_star_two_ge mat tr σ φ ψ u s t (not_lt.1 hts)]
    obtain ⟨L, p, hpl⟩ := locPL_resU mat tr σ φ ψ hφ K u s
    have := integral_coord_mul_eq_zero (⟨t, ht⟩ : Fin u) hpl (fun ζ x => resU_update mat tr σ φ ψ hφ ⟨t, ht⟩ (not_lt.1 hts) ζ x)
    simpa [eg_fin _ ht] using this

/-- The covariance of ξ_t with the whole input of k. -/
def cxU (K u k t : ℕ) : ℝ :=
  ∫ ζ, eg ζ t * inpM σ φ (thetaStarG mat tr σ φ ψ K u) u k (zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ)
    ∂(stdPi u)

lemma cxU_eq {K u k t : ℕ} (hk : k < u) (ht : t < k) (hc : cls mat tr t = oppClass mat tr k) :
    cxU mat tr σ φ ψ K u k t
      = pg (thetaStarG mat tr σ φ ψ K u) 2 k t
        + ∑ s : Fin k, if cls mat tr s = cls mat tr k then
            pg (thetaStarG mat tr σ φ ψ K u) 0 k s
              * (pg (thetaStarG mat tr σ φ ψ K u) 3 s s * pg (thetaStarG mat tr σ φ ψ K u) 2 s t) else 0 := by
  have htu : t < u := ht.trans hk
  set θ := thetaStarG mat tr σ φ ψ K u with hθ
  have hpl : ∀ F : (Fin u → ℝ) → ℝ, (∃ (L : ℝ) (p : ℕ), PseudoLipschitz F L p) →
      Integrable (fun ζ => eg ζ t * F ζ) (stdPi u) := by
    rintro F ⟨L, p, h⟩
    have := integrable_coord_mul_pl (⟨t, htu⟩ : Fin u) h
    simpa [eg_fin _ htu] using this
  have hres := hpl _ (locPL_resU mat tr σ φ ψ hφ K u k)
  have hsgs : ∀ s : Fin k, Integrable (fun ζ : Fin u → ℝ => eg ζ t *
      (if cls mat tr s = cls mat tr k then pg θ 0 k s
        * sg (stG mat tr σ φ u θ ζ) 1 s else 0)) (stdPi u) := by
    intro s
    by_cases hs : cls mat tr s = cls mat tr k
    · simp only [hs, if_true]
      obtain ⟨L, p, h⟩ := locPL_sg_star mat tr σ ψ hφ K u s
      have := (hpl _ ⟨_, _, h⟩).const_mul (pg θ 0 k s)
      refine this.congr (ae_of_all _ fun ζ => ?_)
      simp only
      ring
    · simp only [hs, if_false, mul_zero]
      exact integrable_zero _ _ _
  have hpt : ∀ ζ : Fin u → ℝ, eg ζ t * inpM σ φ θ u k (zG mat tr σ φ u θ ζ)
      = eg ζ t * resU mat tr σ φ ψ K u k ζ + ∑ s : Fin k, eg ζ t *
        (if cls mat tr s = cls mat tr k then pg θ 0 k s * sg (stG mat tr σ φ u θ ζ) 1 s else 0) := by
    intro ζ
    rw [← Finset.mul_sum, ← mul_add]
    congr 1
    unfold resU
    ring
  have hcx : cxU mat tr σ φ ψ K u k t = ∫ ζ, (eg ζ t * resU mat tr σ φ ψ K u k ζ + ∑ s : Fin k, eg ζ t *
        (if cls mat tr s = cls mat tr k then pg θ 0 k s * sg (stG mat tr σ φ u θ ζ) 1 s else 0)) ∂(stdPi u) := by
    unfold cxU
    exact integral_congr_ae (ae_of_all _ hpt)
  rw [hcx, integral_add hres (integrable_finset_sum _ fun s _ => hsgs s),
    integral_finset_sum _ fun s _ => hsgs s]
  congr 1
  · exact (pg_star_two_eq_cov mat tr σ φ ψ hφ hk ht hc).symm
  · refine Finset.sum_congr rfl fun s _ => ?_
    by_cases hs : cls mat tr s = cls mat tr k
    · simp only [hs, if_true]
      have hcs : cls mat tr t = oppClass mat tr s := by
        have h1 := (cls_eq_iff mat tr).1 hs
        have : oppClass mat tr s = oppClass mat tr k := by
          unfold oppClass
          rw [h1.1, h1.2]
        rw [this]
        exact hc
      have := int_dir mat tr σ φ ψ hφ (K := K) (s := s) (t := t) (s.isLt.trans hk) htu hcs
      calc ∫ ζ, eg ζ t * (pg θ 0 k s * sg (stG mat tr σ φ u θ ζ) 1 s) ∂(stdPi u)
          = pg θ 0 k s * ∫ ζ, eg ζ t * sg (stG mat tr σ φ u θ ζ) 1 s ∂(stdPi u) := by
            rw [← integral_const_mul]
            congr 1
            funext ζ
            ring
        _ = _ := by rw [this]
    · simp [hs]

omit hφ in
lemma sum_fin_extend {s k : ℕ} (hsk : s ≤ k) (g : ℕ → ℝ) (hg : ∀ t, s ≤ t → g t = 0) :
    ∑ t : Fin s, g t = ∑ t : Fin k, g t := by
  rw [Fin.sum_univ_eq_sum_range (fun t => g t) s, Fin.sum_univ_eq_sum_range (fun t => g t) k]
  exact Finset.sum_subset (Finset.range_mono hsk) (fun t _ ht => hg t (by simpa using ht))

omit hφ in
lemma sum_fin_lt {u k : ℕ} (hk : k ≤ u) (F : ℕ → ℝ) :
    ∑ s : Fin k, F s = ∑ j : Fin u, if (j : ℕ) < k then F j else 0 := by
  rw [Fin.sum_univ_eq_sum_range F k, Fin.sum_univ_eq_sum_range (fun j => if j < k then F j else 0) u,
    ← Finset.sum_filter]
  congr 1
  ext j
  simp only [Finset.mem_range, Finset.mem_filter]
  omega

omit hφ in
lemma sum_ite_coord {u e : ℕ} (he : e < u) (ξ : Fin u → ℝ) :
    ∑ j : Fin u, (if (j : ℕ) = e then (1 : ℝ) else 0) * ξ j = ξ ⟨e, he⟩ := by
  rw [Finset.sum_eq_single ⟨e, he⟩ (fun j _ hj => by
    simp only [show ¬ ((j : ℕ) = e) from fun h => hj (Fin.ext h), ↓reduceIte, zero_mul]) (by simp)]
  simp


/-- **The decomposition** Z_k = Ẑ_k + Σ_(t<k, opposite class) E[ξ_t x̃^k] dir_t (no pivot hypothesis; the stage u is
    at most the horizon K so that every earlier use of k's class is "used later"). -/
theorem zG_decomp {K u k : ℕ} (hu : u ≤ K) (hk : k < u) (ζ : Fin u → ℝ) :
    zG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ ⟨k, hk⟩
      = (∑ s : Fin k, if cls mat tr s = cls mat tr k then
            pg (thetaStarG mat tr σ φ ψ K u) 0 k s * eg ζ s else 0)
        + pg (thetaStarG mat tr σ φ ψ K u) 0 k k * eg ζ k
        + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
            cxU mat tr σ φ ψ K u k t * sg (stG mat tr σ φ u (thetaStarG mat tr σ φ ψ K u) ζ) 1 t else 0 := by
  set θ := thetaStarG mat tr σ φ ψ K u with hθ
  set S := stG mat tr σ φ u θ ζ with hS
  rw [zG_rec mat tr σ φ hk θ ζ, aRow_star mat tr σ φ ψ S (eg ζ) k]
  have hsame : ∀ s : Fin k, cls mat tr s = cls mat tr k →
      pg θ 0 k s * gamRow mat tr θ S (eg ζ) s
        = pg θ 0 k s * eg ζ s + (pg θ 0 k s * pg θ 3 s s)
          * ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ 2 s t * sg S 1 t else 0 := by
    intro s hs
    have hsu : (s : ℕ) < u := s.isLt.trans hk
    have hl : usedLater mat K s :=
      ⟨k, Finset.mem_Ioo.2 ⟨s.isLt, lt_of_lt_of_le hk hu⟩, ((cls_eq_iff mat tr).1 hs).1.symm⟩
    have hlam : pg θ 3 s s = (pg θ 0 s s)⁻¹ := by
      have := pg_star_lam mat tr σ φ ψ hφ (K := K) hsu
      rw [if_pos hl] at this
      exact this
    have hopp : oppClass mat tr s = oppClass mat tr k := by
      have h1 := (cls_eq_iff mat tr).1 hs
      unfold oppClass
      rw [h1.1, h1.2]
    have hext : (∑ t : Fin s, if cls mat tr t = oppClass mat tr s then pg θ 2 s t * sg S 1 t else 0)
        = ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ 2 s t * sg S 1 t else 0 := by
      rw [hopp]
      refine sum_fin_extend s.isLt.le (fun t => if cls mat tr t = oppClass mat tr k then pg θ 2 s t * sg S 1 t else 0)
        (fun t ht => ?_)
      rw [hθ, pg_star_two_ge mat tr σ φ ψ u s t ht]
      simp
    unfold gamRow
    rw [aRow_star mat tr σ φ ψ S (eg ζ) s, hext, hlam]
    by_cases h0 : pg θ 0 s s = 0
    · have := pg_star_zero_below mat tr σ φ ψ hφ (K := K) (u := u) hk s.isLt hs h0
      rw [this]
      simp
    · field_simp
  have hA : (∑ s : Fin k, if cls mat tr s = cls mat tr k then
        pg θ 0 k s * gamRow mat tr θ S (eg ζ) s else 0)
      = (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * eg ζ s else 0)
        + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
            (∑ s : Fin k, if cls mat tr s = cls mat tr k then
              pg θ 0 k s * pg θ 3 s s * pg θ 2 s t else 0) * sg S 1 t else 0 := by
    have h1 : (∑ s : Fin k, if cls mat tr s = cls mat tr k then
          pg θ 0 k s * gamRow mat tr θ S (eg ζ) s else 0)
        = (∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * eg ζ s else 0)
          + ∑ s : Fin k, if cls mat tr s = cls mat tr k then (pg θ 0 k s * pg θ 3 s s)
            * ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ 2 s t * sg S 1 t else 0 else 0 := by
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun s _ => ?_
      by_cases hs : cls mat tr s = cls mat tr k
      · simp only [hs, if_true]
        exact hsame s hs
      · simp [hs]
    rw [h1]
    congr 1
    have h2 : ∀ s : Fin k, (if cls mat tr s = cls mat tr k then (pg θ 0 k s * pg θ 3 s s)
          * ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ 2 s t * sg S 1 t else 0 else 0)
        = ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
            (if cls mat tr s = cls mat tr k then pg θ 0 k s * pg θ 3 s s * pg θ 2 s t else 0) * sg S 1 t else 0 := by
      intro s
      by_cases hs : cls mat tr s = cls mat tr k
      · simp only [hs, if_true]
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun t _ => ?_
        split_ifs <;> ring
      · simp [hs]
    simp_rw [h2]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : cls mat tr t = oppClass mat tr k
    · simp only [ht, if_true]
      rw [← Finset.sum_mul]
    · simp [ht]
  rw [hA]
  have hB : (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then cxU mat tr σ φ ψ K u k t * sg S 1 t else 0)
      = (∑ t : Fin k, if cls mat tr t = oppClass mat tr k then
          (∑ s : Fin k, if cls mat tr s = cls mat tr k then
              pg θ 0 k s * pg θ 3 s s * pg θ 2 s t else 0) * sg S 1 t else 0)
        + ∑ t : Fin k, if cls mat tr t = oppClass mat tr k then pg θ 2 k t * sg S 1 t else 0 := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    by_cases ht : cls mat tr t = oppClass mat tr k
    · simp only [ht, if_true]
      rw [cxU_eq mat tr σ φ ψ hφ hk t.isLt ht]
      have : (∑ s : Fin k, if cls mat tr s = cls mat tr k then
          pg θ 0 k s * (pg θ 3 s s * pg θ 2 s t) else 0)
          = ∑ s : Fin k, if cls mat tr s = cls mat tr k then pg θ 0 k s * pg θ 3 s s * pg θ 2 s t else 0 := by
        refine Finset.sum_congr rfl fun s _ => ?_
        split_ifs <;> ring
      rw [this]
      ring
    · simp [ht]
  rw [hB]
  ring

end TensorEngine.Programs.GenX
