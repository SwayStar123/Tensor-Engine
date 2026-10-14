/- NETSOR⊤+ (programs with scalar moments), part (II): every coordinate of the row map is pseudo-Lipschitz in
   (parameters, row), uniformly for parameters near any θ₀ (`locPL_stGM`); the moments enter the inputs through the
   parameters, so the nonlinearities must be jointly pseudo-Lipschitz in (moments, row) (`JointPL`). (Copy of
   `General/RowLoc.lean` for parameter arrays with a moment slot.) -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.General.X.MRowAlg
import TensorEngine.Proofs.Programs.General.RowLoc

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

section Generic

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {m : ℕ} {θ₀ : Θ}

variable {k k' : ℕ} {P : Θ → ParG k'} (hP : ∀ q s t, LocPL (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
  {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocPL (fun θ e => S θ e s q) θ₀)
  {ev : Θ → (Fin m → ℝ) → ℕ → ℝ} (hev : ∀ s, LocPL (fun θ e => ev θ e s) θ₀)
include hP hS hev

lemma locPL_aRowM (s : ℕ) : LocPL (fun θ e => aRow mat tr (P θ) (S θ e) (ev θ e) s) θ₀ := by
  unfold aRow
  refine (hev s).sub (LocPL.finset_sum (F := fun (t : Fin s) θ e => if cls mat tr t = oppClass mat tr s then
    pg (P θ) 1 s t * sg (S θ e) 1 t else 0) _ fun t _ => ?_)
  exact LocPL.ite_const _ ((hP 1 s t).mul (locPL_sg hS 1 t))

lemma locPL_gamRowM (s : ℕ) : LocPL (fun θ e => gamRow mat tr (P θ) (S θ e) (ev θ e) s) θ₀ := by
  unfold gamRow
  refine (hP 3 s s).mul (((hP 0 s s).mul (locPL_aRowM mat tr hP hS hev s)).add
    (LocPL.finset_sum (F := fun (t : Fin s) θ e => if cls mat tr t = oppClass mat tr s then
      pg (P θ) 2 s t * sg (S θ e) 1 t else 0) _ fun t _ => ?_))
  exact LocPL.ite_const _ ((hP 2 s t).mul (locPL_sg hS 1 t))

end Generic

section Row

variable {Θ : Type*} [SeminormedAddCommGroup Θ] {m : ℕ} {θ₀ : Θ}

/-- The inputs (moments read from the parameters) are LocPL when φ is jointly pseudo-Lipschitz. -/
lemma locPL_inpM (hφ : JointPL φ) {k k' : ℕ} {P : Θ → ParG k'}
    (hP : ∀ q s t, LocPL (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
    {u : Θ → (Fin m → ℝ) → Fin k → ℝ} (hu : ∀ j, LocPL (fun θ e => u θ e j) θ₀) (a : ℕ) :
    LocPL (fun θ e => inpM σ φ (P θ) k a (u θ e)) θ₀ := by
  by_cases h : a ≤ k
  · obtain ⟨L, p, hL⟩ := hφ a
    have hF : ∀ j : Fin (a + a), LocPL (fun θ e => (Fin.append (fun b : Fin a => pg (P θ) 4 b b)
        (fun c : Fin a => u θ e (Fin.castLE h c)) : Fin (a + a) → ℝ) j) θ₀ := by
      intro j
      refine Fin.addCases (fun b => ?_) (fun c => ?_) j
      · simp only [Fin.append_left]
        exact hP 4 b b
      · simp only [Fin.append_right]
        exact hu _
    refine LocPL.congr (fun θ e => ?_) ((LocPL.const (σ a)).mul (LocPL.comp_pl hL hF))
    simp only [inpM, dif_pos h, Fin.append_left, Fin.append_right]
  · refine LocPL.congr (fun θ e => ?_) (LocPL.const (Θ := Θ) (K := m) (θ₀ := θ₀) 0)
    simp only [inpM, dif_neg h]

lemma locPL_newGM {k : ℕ} {P : Θ → ParG (k + 1)} (hP : ∀ q s t, LocPL (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
    {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocPL (fun θ e => S θ e s q) θ₀)
    {ev : Θ → (Fin m → ℝ) → ℕ → ℝ} (hev : ∀ s, LocPL (fun θ e => ev θ e s) θ₀) :
    LocPL (fun θ e => newG mat tr (P θ) (S θ e) (ev θ e)) θ₀ := by
  unfold newG
  refine ((LocPL.finset_sum (F := fun (s : Fin k) θ e => if cls mat tr s = cls mat tr k then
    pg (P θ) 0 k s * gamRow mat tr (P θ) (S θ e) (ev θ e) s else 0) _ fun s _ => ?_).add
    ((hP 0 k k).mul (locPL_aRowM mat tr hP hS hev k))).add
    (LocPL.finset_sum (F := fun (t : Fin k) θ e => if cls mat tr t = oppClass mat tr k then
      pg (P θ) 2 k t * sg (S θ e) 1 t else 0) _ fun t _ => ?_)
  · exact LocPL.ite_const _ ((hP 0 k s).mul (locPL_gamRowM mat tr hP hS hev s))
  · exact LocPL.ite_const _ ((hP 2 k t).mul (locPL_sg hS 1 t))

lemma locPL_newDM (hφ : JointPL φ) {k : ℕ} {P : Θ → ParG (k + 1)}
    (hP : ∀ q s t, LocPL (fun θ (_ : Fin m → ℝ) => pg (P θ) q s t) θ₀)
    {S : Θ → (Fin m → ℝ) → Fin k → Fin 2 → ℝ} (hS : ∀ s q, LocPL (fun θ e => S θ e s q) θ₀) :
    LocPL (fun θ e => newD mat tr σ φ (P θ) (S θ e)) θ₀ := by
  unfold newD
  refine (hP 3 k k).mul ((locPL_inpM σ φ hφ hP (u := fun θ e j => S θ e j 0) (fun j => hS j 0) k).sub
    (LocPL.finset_sum (F := fun (u : Fin k) θ e => if cls mat tr u = cls mat tr k then
      pg (P θ) 0 k u * sg (S θ e) 1 u else 0) _ fun u _ => ?_))
  exact LocPL.ite_const _ ((hP 0 k u).mul (locPL_sg hS 1 u))

end Row

/-! ### The parameters enter Lipschitz-ly -/

lemma pg_lipM {k : ℕ} (q : Fin 5) (s t : ℕ) (θ θ' : ParG k) : |pg θ q s t - pg θ' q s t| ≤ ‖θ - θ'‖ := by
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

lemma restP_lipM {k : ℕ} (θ θ' : ParG (k + 1)) : ‖restP θ - restP θ'‖ ≤ ‖θ - θ'‖ := by
  refine (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun s =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg _)).2 fun t => ?_
  calc ‖(restP θ - restP θ') s t‖ = ‖(θ - θ') (Fin.castSucc s) (Fin.castSucc t)‖ := rfl
    _ ≤ ‖(θ - θ') (Fin.castSucc s)‖ := norm_le_pi_norm _ _
    _ ≤ ‖θ - θ'‖ := norm_le_pi_norm _ _

lemma locPL_pgM {k m : ℕ} (θ₀ : ParG k) (q : Fin 5) (s t : ℕ) :
    LocPL (K := m) (fun (θ : ParG k) _ => pg θ q s t) θ₀ :=
  LocPL.param (pg_lipM q s t)

/-- **Every coordinate of the row map is LocPL** (pseudo-Lipschitz in (parameters, row), uniformly near θ₀). -/
theorem locPL_stGM (hφ : JointPL φ) :
    ∀ (k : ℕ) (θ₀ : ParG k) (s : Fin k) (q : Fin 2), LocPL (fun θ e => stG mat tr σ φ k θ e s q) θ₀
  | 0, _, s, _ => s.elim0
  | k + 1, θ₀, s, q => by
      have hS : ∀ (s : Fin k) (q : Fin 2), LocPL (fun (θ : ParG (k + 1)) (e : Fin (k + 1) → ℝ) =>
          stG mat tr σ φ k (restP θ) (Fin.init e) s q) θ₀ := fun s q =>
        (locPL_stGM hφ k (restP θ₀) s q).comp_lip (g := restP) rfl restP_lipM
          (r := fun (e : Fin (k + 1) → ℝ) => Fin.init e) (fun a b => norm_init_sub_le a b) (fun a => norm_init_le a)
      have hP := fun q s t => locPL_pgM (m := k + 1) θ₀ q s t
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · have hG := locPL_newGM mat tr (P := id) hP hS (ev := fun _ e => eg e) (fun s => locPL_eg s)
        have hD := locPL_newDM mat tr σ φ hφ (P := id) hP hS
        refine LocPL.congr (fun θ e => ?_) (LocPL.ite_const (q = 0) hG |>.add (LocPL.ite_const (q = 1) hD))
        show _ = stG mat tr σ φ (k + 1) θ e (Fin.last k) q
        simp only [stG, Fin.snoc_last, id]
        fin_cases q <;> simp
      · refine LocPL.congr (fun θ e => ?_) (hS s' q)
        simp only [stG, Fin.snoc_castSucc]

/-- A pseudo-Lipschitz function of the G-var coordinates of the row map is LocPL. -/
lemma locPL_comp_zGM (hφ : JointPL φ) {k : ℕ} (θ₀ : ParG k)
    {ψ : (Fin k → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hψ : PseudoLipschitz ψ L p) :
    LocPL (fun θ e => ψ (zG mat tr σ φ k θ e)) θ₀ :=
  LocPL.comp_pl hψ (F := fun j θ e => stG mat tr σ φ k θ e j 0) fun j => locPL_stGM mat tr σ φ hφ k θ₀ j 0

/-- The inputs of the row map (moments read from the parameters) are LocPL. -/
lemma locPL_inp_zGM (hφ : JointPL φ) {k : ℕ} (θ₀ : ParG k) (a : ℕ) :
    LocPL (fun θ e => inpM σ φ θ k a (zG mat tr σ φ k θ e)) θ₀ :=
  locPL_inpM σ φ hφ (P := id) (fun q s t => locPL_pgM θ₀ q s t)
    (u := fun θ e j => stG mat tr σ φ k θ e j 0) (fun j => locPL_stGM mat tr σ φ hφ k θ₀ j 0) a

/-- A jointly pseudo-Lipschitz function of (stored moments, G-var coordinates) of the row map is LocPL. -/
lemma locPL_mom_zGM (hφ : JointPL φ) {ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hψ : JointPL ψ) {k : ℕ}
    (θ₀ : ParG k) : LocPL (fun θ e => ψ k (fun b : Fin k => pg θ 4 b b) (zG mat tr σ φ k θ e)) θ₀ := by
  have h := locPL_inpM (fun _ => 1) ψ hψ (P := id) (fun q s t => locPL_pgM θ₀ q s t)
    (u := fun θ e j => stG mat tr σ φ k θ e j 0) (fun j => locPL_stGM mat tr σ φ hφ k θ₀ j 0) k
  refine LocPL.congr (fun θ e => ?_) h
  simp only [inpM, dif_pos le_rfl, one_mul, id]
  rfl

end TensorEngine.Programs.GenX
