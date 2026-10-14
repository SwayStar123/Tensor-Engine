/- General NETSOR⊤, part (II): every coordinate of the row map is pseudo-Lipschitz in (parameters, row), uniformly
   for parameters near any θ₀ (`locPL_stG`), so the LLN with a random parameter (`lln_param`) applies to it. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.RowAlg
import TensorEngine.Proofs.Programs.Transpose.MasterT

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ)

section Generic

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {m : ℕ} {θ₀ : Θ}

lemma LocPL.sub {F G : Θ → (Fin m → ℝ) → ℝ} (hF : LocPL F θ₀) (hG : LocPL G θ₀) :
    LocPL (fun θ e => F θ e - G θ e) θ₀ :=
  LocPL.congr (fun θ e => by ring) (hF.add ((LocPL.const (-1)).mul hG))

lemma LocPL.ite_const (p : Prop) [Decidable p] {F : Θ → (Fin m → ℝ) → ℝ} (hF : LocPL F θ₀) :
    LocPL (fun θ e => if p then F θ e else 0) θ₀ := by
  by_cases h : p
  · simp only [h, if_true]
    exact hF
  · simp only [h, if_false]
    exact LocPL.const 0

/-- A pseudo-Lipschitz function of the row at fixed parameter θ₀ (hence continuous). -/
lemma LocPL.pl_at {F : Θ → (Fin m → ℝ) → ℝ} (hF : LocPL F θ₀) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (F θ₀) L p := by
  obtain ⟨L, p, h⟩ := hF
  refine ⟨L, p, fun e e' => ?_⟩
  have := h θ₀ θ₀ e e' (by simp) (by simp)
  simpa using this

lemma LocPL.continuous_at₀ {F : Θ → (Fin m → ℝ) → ℝ} (hF : LocPL F θ₀) : Continuous (F θ₀) := by
  obtain ⟨L, p, h⟩ := hF.pl_at
  exact h.continuous

lemma locPL_eg (s : ℕ) : LocPL (Θ := Θ) (fun _ (e : Fin m → ℝ) => eg e s) θ₀ := by
  by_cases hs : s < m
  · refine LocPL.congr (fun θ e => ?_) (LocPL.of_pl (Θ := Θ) (θ₀ := θ₀) (pseudoLipschitz_coord ⟨s, hs⟩))
    simp only [eg, dif_pos hs]
  · refine LocPL.congr (fun θ e => ?_) (LocPL.const (Θ := Θ) (K := m) (θ₀ := θ₀) 0)
    simp only [eg, dif_neg hs]

lemma locPL_sg {k : ℕ} {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocPL (fun θ e => S θ e s q) θ₀)
    (q : Fin 2) (t : ℕ) : LocPL (fun θ e => sg (S θ e) q t) θ₀ := by
  by_cases ht : t < k
  · refine LocPL.congr (fun θ e => ?_) (hS ⟨t, ht⟩ q)
    simp only [sg, dif_pos ht]
  · refine LocPL.congr (fun θ e => ?_) (LocPL.const (Θ := Θ) (K := m) (θ₀ := θ₀) 0)
    simp only [sg, dif_neg ht]

variable {k k' : ℕ} {P : Θ → ParG k'} (hP : ∀ q s t, LocPL (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
  {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocPL (fun θ e => S θ e s q) θ₀)
  {ev : Θ → (Fin m → ℝ) → ℕ → ℝ} (hev : ∀ s, LocPL (fun θ e => ev θ e s) θ₀)
include hP hS hev

lemma locPL_aRow (s : ℕ) : LocPL (fun θ e => aRow mat tr (P θ) (S θ e) (ev θ e) s) θ₀ := by
  unfold aRow
  refine (hev s).sub (LocPL.finset_sum (F := fun (t : Fin s) θ e => if cls mat tr t = oppClass mat tr s then
    pg (P θ) 1 s t * sg (S θ e) 1 t else 0) _ fun t _ => ?_)
  exact LocPL.ite_const _ ((hP 1 s t).mul (locPL_sg hS 1 t))

lemma locPL_gamRow (s : ℕ) : LocPL (fun θ e => gamRow mat tr (P θ) (S θ e) (ev θ e) s) θ₀ := by
  unfold gamRow
  refine (hP 3 s s).mul (((hP 0 s s).mul (locPL_aRow mat tr hP hS hev s)).add
    (LocPL.finset_sum (F := fun (t : Fin s) θ e => if cls mat tr t = oppClass mat tr s then
      pg (P θ) 2 s t * sg (S θ e) 1 t else 0) _ fun t _ => ?_))
  exact LocPL.ite_const _ ((hP 2 s t).mul (locPL_sg hS 1 t))

end Generic

section Row

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {m : ℕ} {θ₀ : Θ}

lemma locPL_newG {k : ℕ} {P : Θ → ParG (k + 1)} (hP : ∀ q s t, LocPL (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
    {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocPL (fun θ e => S θ e s q) θ₀)
    {ev : Θ → (Fin m → ℝ) → ℕ → ℝ} (hev : ∀ s, LocPL (fun θ e => ev θ e s) θ₀) :
    LocPL (fun θ e => newG mat tr (P θ) (S θ e) (ev θ e)) θ₀ := by
  unfold newG
  refine ((LocPL.finset_sum (F := fun (s : Fin k) θ e => if cls mat tr s = cls mat tr k then
    pg (P θ) 0 k s * gamRow mat tr (P θ) (S θ e) (ev θ e) s else 0) _ fun s _ => ?_).add
    ((hP 0 k k).mul (locPL_aRow mat tr hP hS hev k))).add
    (LocPL.finset_sum (F := fun (t : Fin k) θ e => if cls mat tr t = oppClass mat tr k then
      pg (P θ) 2 k t * sg (S θ e) 1 t else 0) _ fun t _ => ?_)
  · exact LocPL.ite_const _ ((hP 0 k s).mul (locPL_gamRow mat tr hP hS hev s))
  · exact LocPL.ite_const _ ((hP 2 k t).mul (locPL_sg hS 1 t))

lemma locPL_newD (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) {k : ℕ} {P : Θ → ParG (k + 1)}
    (hP : ∀ q s t, LocPL (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
    {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocPL (fun θ e => S θ e s q) θ₀) :
    LocPL (fun θ e => newD mat tr σ φ (P θ) (S θ e)) θ₀ := by
  unfold newD
  obtain ⟨Lx, px, hx⟩ := pseudoLipschitz_inp (σ := σ) hφ k k
  refine (hP 3 k k).mul ((LocPL.comp_pl hx (F := fun j θ e => S θ e j 0) fun j => hS j 0).sub
    (LocPL.finset_sum (F := fun (u : Fin k) θ e => if cls mat tr u = cls mat tr k then
      pg (P θ) 0 k u * sg (S θ e) 1 u else 0) _ fun u _ => ?_))
  exact LocPL.ite_const _ ((hP 0 k u).mul (locPL_sg hS 1 u))

end Row

/-! ### The parameters enter Lipschitz-ly -/

lemma pg_lip {k : ℕ} (q : Fin 4) (s t : ℕ) (θ θ' : ParG k) : |pg θ q s t - pg θ' q s t| ≤ ‖θ - θ'‖ := by
  unfold pg
  by_cases hs : s < k
  · by_cases ht : t < k
    · rw [dif_pos hs, dif_pos ht, dif_pos hs, dif_pos ht]
      calc |θ ⟨s, hs⟩ ⟨t, ht⟩ q - θ' ⟨s, hs⟩ ⟨t, ht⟩ q| = ‖(θ - θ') ⟨s, hs⟩ ⟨t, ht⟩ q‖ := by
            rw [Real.norm_eq_abs]
            rfl
        _ ≤ ‖(θ - θ') ⟨s, hs⟩ ⟨t, ht⟩‖ := norm_le_pi_norm _ q
        _ ≤ ‖(θ - θ') ⟨s, hs⟩‖ := norm_le_pi_norm _ _
        _ ≤ ‖θ - θ'‖ := norm_le_pi_norm _ _
    · rw [dif_pos hs, dif_neg ht, dif_pos hs, dif_neg ht, sub_self, abs_zero]
      exact norm_nonneg _
  · rw [dif_neg hs, dif_neg hs, sub_self, abs_zero]
    exact norm_nonneg _

lemma restP_lip {k : ℕ} (θ θ' : ParG (k + 1)) : ‖restP θ - restP θ'‖ ≤ ‖θ - θ'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun s =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun t => ?_
  calc ‖(restP θ - restP θ') s t‖ = ‖(θ - θ') (Fin.castSucc s) (Fin.castSucc t)‖ := rfl
    _ ≤ ‖(θ - θ') (Fin.castSucc s)‖ := norm_le_pi_norm _ _
    _ ≤ ‖θ - θ'‖ := norm_le_pi_norm _ _

lemma locPL_pg {k m : ℕ} (θ₀ : ParG k) (q : Fin 4) (s t : ℕ) :
    LocPL (K := m) (fun (θ : ParG k) _ => pg θ q s t) θ₀ :=
  LocPL.param (pg_lip q s t)

/-- **Every coordinate of the row map is LocPL** (pseudo-Lipschitz in (parameters, row), uniformly near θ₀). -/
theorem locPL_stG (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) :
    ∀ (k : ℕ) (θ₀ : ParG k) (s : Fin k) (q : Fin 2), LocPL (fun θ e => stG mat tr σ φ k θ e s q) θ₀
  | 0, _, s, _ => s.elim0
  | k + 1, θ₀, s, q => by
      have hS : ∀ (s : Fin k) (q : Fin 2), LocPL (fun (θ : ParG (k + 1)) (e : Fin (k + 1) → ℝ) =>
          stG mat tr σ φ k (restP θ) (Fin.init e) s q) θ₀ := fun s q =>
        (locPL_stG hφ k (restP θ₀) s q).comp_lip (g := restP) rfl restP_lip
          (r := fun (e : Fin (k + 1) → ℝ) => Fin.init e) (fun a b => norm_init_sub_le a b) (fun a => norm_init_le a)
      have hP := fun q s t => locPL_pg (m := k + 1) θ₀ q s t
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · have hG := locPL_newG mat tr (P := id) hP hS (ev := fun _ e => eg e) (fun s => locPL_eg s)
        have hD := locPL_newD mat tr σ φ hφ (P := id) hP hS
        refine LocPL.congr (fun θ e => ?_) (LocPL.ite_const (q = 0) hG |>.add (LocPL.ite_const (q = 1) hD))
        show _ = stG mat tr σ φ (k + 1) θ e (Fin.last k) q
        simp only [stG, Fin.snoc_last, id]
        fin_cases q <;> simp
      · refine LocPL.congr (fun θ e => ?_) (hS s' q)
        simp only [stG, Fin.snoc_castSucc]

/-- A pseudo-Lipschitz function of the G-var coordinates of the row map is LocPL. -/
lemma locPL_comp_zG (hφ : ∀ m, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ m) L p) {k : ℕ} (θ₀ : ParG k)
    {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) :
    LocPL (fun θ e => ψ (zG mat tr σ φ k θ e)) θ₀ :=
  LocPL.comp_pl hψ (F := fun j θ e => stG mat tr σ φ k θ e j 0) fun j => locPL_stG mat tr σ φ hφ k θ₀ j 0

end TensorEngine.Programs
