/- Later-use pivots for programs with piecewise nonlinearities (round 3, NonSmooth).

   `GenX.pivot_sq_eq` / `pivot_ne_of_dep` (MPivot.lean) assume jointly pseudo-Lipschitz φ (continuity of the
   residual). Here:
   * `PB`: measurable with polynomial growth; the row map is PB for piecewise nonlinearities (`pb_stG`);
   * `pivot_sq_eq_pw`: Gram-Schmidt in L² (E res_u² = L*_uu² when the earlier pivots of u's class are nonzero);
   * `pivot_ne_pw`: the pivot is nonzero as soon as the residual is nonzero on a set of positive measure;
   * `stdPi_pos_of_sections`: Fubini for positivity: if on a positive-measure set A (not depending on coordinate j)
     every section of S along j has positive length, then S has positive measure. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.NonSmooth.Master

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Limits (PseudoLipschitz)

/-! ### Measurable functions with polynomial growth -/

/-- Measurable, with |f ξ| ≤ C (1 + ‖ξ‖)^p. -/
def PB {m : ℕ} (f : (Fin m → ℝ) → ℝ) : Prop :=
  Measurable f ∧ ∃ (C : ℝ) (p : ℕ), 0 ≤ C ∧ ∀ ξ, |f ξ| ≤ C * (1 + ‖ξ‖) ^ p

section PBcalc

variable {m : ℕ}

lemma PB.const (c : ℝ) : PB (m := m) fun _ => c :=
  ⟨measurable_const, |c|, 0, abs_nonneg c, fun ξ => by simp⟩

lemma PB.coord (j : Fin m) : PB (m := m) fun ξ => ξ j :=
  ⟨measurable_pi_apply j, 1, 1, zero_le_one, fun ξ => by
    rw [one_mul, pow_one]
    have := norm_le_pi_norm ξ j
    rw [Real.norm_eq_abs] at this
    linarith [norm_nonneg ξ]⟩

lemma PB.comp_pl {r : ℕ} {g : (Fin r → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hg : PseudoLipschitz g L p)
    {f : Fin r → (Fin m → ℝ) → ℝ} (hf : ∀ i, PB (f i)) : PB fun ξ => g fun i => f i ξ := by
  choose hm C q hC hb using hf
  set Ca := ∑ i, C i
  set Q := ∑ i, q i
  have hCa : 0 ≤ Ca := sum_nonneg fun i _ => hC i
  refine ⟨hg.continuous.measurable.comp (measurable_pi_iff.2 hm), (|g 0| + |L|) * (1 + Ca) ^ (p + 1),
    Q * (p + 1), by positivity, fun ξ => ?_⟩
  have hv : ‖fun i => f i ξ‖ ≤ Ca * (1 + ‖ξ‖) ^ Q :=
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hb i ξ).trans (bnd_mono ξ (hC i) (single_le_sum (f := C) (fun i _ => hC i) (mem_univ i))
        (single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (mem_univ i)))
  have h1 : 1 + ‖fun i => f i ξ‖ ≤ (1 + Ca) * (1 + ‖ξ‖) ^ Q := by
    have : (1 : ℝ) ≤ (1 + ‖ξ‖) ^ Q := one_le_pow₀ (one_le_one_add_norm ξ)
    nlinarith
  calc |g fun i => f i ξ| ≤ (|g 0| + |L|) * (1 + ‖fun i => f i ξ‖) ^ (p + 1) := hg.growth _
    _ ≤ (|g 0| + |L|) * ((1 + Ca) * (1 + ‖ξ‖) ^ Q) ^ (p + 1) := by gcongr
    _ = (|g 0| + |L|) * (1 + Ca) ^ (p + 1) * (1 + ‖ξ‖) ^ (Q * (p + 1)) := by rw [mul_pow, ← pow_mul]; ring

lemma PB.add {f g : (Fin m → ℝ) → ℝ} (hf : PB f) (hg : PB g) : PB fun ξ => f ξ + g ξ := by
  have h := PB.comp_pl pl_add2 (f := ![f, g]) (fun i => by fin_cases i <;> assumption)
  simpa using h

lemma PB.mul {f g : (Fin m → ℝ) → ℝ} (hf : PB f) (hg : PB g) : PB fun ξ => f ξ * g ξ := by
  obtain ⟨L, p, hp⟩ := pl_mul2
  have h := PB.comp_pl hp (f := ![f, g]) (fun i => by fin_cases i <;> assumption)
  simpa using h

lemma PB.sub {f g : (Fin m → ℝ) → ℝ} (hf : PB f) (hg : PB g) : PB fun ξ => f ξ - g ξ := by
  have h := hf.add ((PB.const (-1)).mul hg)
  refine (funext fun ξ => ?_ : (fun ξ => f ξ + -1 * g ξ) = fun ξ => f ξ - g ξ) ▸ h
  ring

lemma PB.finset_sum {ι : Type*} (S : Finset ι) {f : ι → (Fin m → ℝ) → ℝ} (hf : ∀ i ∈ S, PB (f i)) :
    PB fun ξ => ∑ i ∈ S, f i ξ := by
  classical
  induction S using Finset.induction_on with
  | empty => simpa using PB.const (m := m) 0
  | insert j S hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact (hf j (Finset.mem_insert_self j S)).add (ih fun i hi => hf i (Finset.mem_insert_of_mem hi))

lemma PB.ite_const (P : Prop) [Decidable P] {f : (Fin m → ℝ) → ℝ} (hf : PB f) :
    PB fun ξ => if P then f ξ else 0 := by
  by_cases h : P
  · simpa [h] using hf
  · simpa [h] using PB.const (m := m) 0

lemma PB.heav {f : (Fin m → ℝ) → ℝ} (hf : Measurable f) : PB fun ξ => heav (f ξ) :=
  ⟨measurable_heav.comp hf, 1, 0, zero_le_one, fun ξ => by simpa using abs_heav_le (f ξ)⟩

lemma PB.comp_lip {m' : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : PB f) {r : (Fin m' → ℝ) → (Fin m → ℝ)}
    (hr : Measurable r) (hr0 : ∀ a, ‖r a‖ ≤ ‖a‖) : PB fun e => f (r e) := by
  obtain ⟨hm, C, p, hC, hb⟩ := hf
  refine ⟨hm.comp hr, C, p, hC, fun e => (hb (r e)).trans ?_⟩
  gcongr
  exact hr0 e

lemma PB.eval {d : ℕ} {u : Fin d → (Fin m → ℝ) → ℝ} (hu : ∀ i, PB (u i)) :
    ∀ (ex : PExpr d), ex.WF → PB fun ξ => ex.eval fun i => u i ξ
  | .var j, _ => hu j
  | .comp g args, h => by
      obtain ⟨⟨L, p, hg⟩, ha⟩ := h
      exact PB.comp_pl hg (f := fun i ξ => (args i).eval fun i' => u i' ξ) fun i => PB.eval hu (args i) (ha i)
  | .step κ, h => PB.heav (PB.eval hu κ h).1

lemma PB.integrable_mul {f g : (Fin m → ℝ) → ℝ} (hf : PB f) (hg : PB g) :
    Integrable (fun ξ => f ξ * g ξ) (stdPi m) := by
  obtain ⟨hm, C, p, hC, hb⟩ := hf.mul hg
  exact integrable_of_bound hm hb

lemma PB.of_pl {f : (Fin m → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hf : PseudoLipschitz f L p) : PB f :=
  PB.comp_pl hf (f := fun i ξ => ξ i) PB.coord

/-- A vector of PB coordinates is measurable with a finite second moment under the standard Gaussian. -/
lemma integrable_sq_of_pb {k : ℕ} {Φ : (Fin m → ℝ) → Fin k → ℝ} (h : ∀ i, PB fun ξ => Φ ξ i) :
    Measurable Φ ∧ Integrable (fun ξ => (1 + ‖Φ ξ‖) ^ 2) (stdPi m) := by
  have hm : Measurable Φ := measurable_pi_iff.2 fun i => (h i).1
  choose _ C q hC hb using h
  refine ⟨hm, ?_⟩
  set Ca := ∑ i, C i with hCa
  set Q := ∑ i, q i with hQ
  have hCa0 : 0 ≤ Ca := sum_nonneg fun i _ => hC i
  have hnorm : ∀ ξ, ‖Φ ξ‖ ≤ Ca * (1 + ‖ξ‖) ^ Q := fun ξ =>
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hb i ξ).trans (bnd_mono ξ (hC i) (single_le_sum (f := C) (fun i _ => hC i) (mem_univ i))
        (single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (mem_univ i)))
  refine integrable_of_bound (C := (1 + Ca) ^ 2) (p := 2 * Q)
    ((measurable_const.add hm.norm).pow_const 2) fun ξ => ?_
  have h1 : 1 ≤ (1 + ‖ξ‖) ^ Q := one_le_pow₀ (by linarith [norm_nonneg ξ])
  have h2 : 1 + ‖Φ ξ‖ ≤ (1 + Ca) * (1 + ‖ξ‖) ^ Q := by
    have := hnorm ξ
    nlinarith
  rw [abs_of_nonneg (by positivity), pow_mul', ← mul_pow]
  exact pow_le_pow_left₀ (by positivity) h2 2

end PBcalc

/-! ### The row map is PB -/

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) {eφ eψ : (a : ℕ) → PExpr (a + a)}

lemma pb_inp (hφ : PWF eφ) {m k k' : ℕ} (θ : ParG k') {u : (Fin m → ℝ) → Fin k → ℝ} (hu : ∀ j, PB fun e => u e j)
    (a : ℕ) : PB fun e => inpM σ (pwFun eφ) θ k a (u e) := by
  by_cases h : a ≤ k
  · have hF : ∀ j : Fin (a + a), PB fun e => (Fin.append (fun b : Fin a => pg θ 4 b b)
        (fun c : Fin a => u e (Fin.castLE h c)) : Fin (a + a) → ℝ) j := by
      intro j
      refine Fin.addCases (fun b => ?_) (fun c => ?_) j
      · simp only [Fin.append_left]
        exact PB.const _
      · simp only [Fin.append_right]
        exact hu _
    have hE := PB.eval hF (eφ a) (hφ a)
    refine (funext fun e => ?_ : _ = fun e => inpM σ (pwFun eφ) θ k a (u e)) ▸ (PB.const (σ a)).mul hE
    simp only [inpM, dif_pos h, pwFun]
  · refine (funext fun e => ?_ : _ = fun e => inpM σ (pwFun eφ) θ k a (u e)) ▸ PB.const (m := m) 0
    simp only [inpM, dif_neg h]

/-- Every coordinate of the row map at fixed parameters is measurable with polynomial growth. -/
theorem pb_stG (hφ : PWF eφ) :
    ∀ (k : ℕ) (θ : ParG k) (s : Fin k) (q : Fin 2), PB fun e => stG mat tr σ (pwFun eφ) k θ e s q
  | 0, _, s, _ => s.elim0
  | k + 1, θ, s, q => by
      have hS : ∀ (s : Fin k) (q : Fin 2), PB fun e : Fin (k + 1) → ℝ =>
          stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e) s q := fun s q =>
        (pb_stG hφ k (restP θ) s q).comp_lip (Programs.measurable_init k) (fun a => Programs.norm_init_le a)
      have hsg : ∀ (q : Fin 2) (t : ℕ), PB fun e : Fin (k + 1) → ℝ =>
          sg (stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e)) q t := by
        intro q t
        by_cases ht : t < k
        · simpa [sg, dif_pos ht] using hS ⟨t, ht⟩ q
        · simpa [sg, dif_neg ht] using PB.const (m := k + 1) 0
      have heg : ∀ s : ℕ, PB fun e : Fin (k + 1) → ℝ => eg e s := by
        intro s
        unfold eg
        by_cases hs : s < k + 1
        · simp only [dif_pos hs]
          exact PB.coord (m := k + 1) ⟨s, hs⟩
        · simp only [dif_neg hs]
          exact PB.const (m := k + 1) 0
      have haRow : ∀ s : ℕ, PB fun e : Fin (k + 1) → ℝ =>
          aRow mat tr θ (stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e)) (eg e) s := fun s =>
        (heg s).sub (PB.finset_sum _ fun t _ => PB.ite_const _ ((PB.const _).mul (hsg 1 t)))
      have hgam : ∀ s : ℕ, PB fun e : Fin (k + 1) → ℝ =>
          gamRow mat tr θ (stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e)) (eg e) s := fun s =>
        (PB.const _).mul (((PB.const _).mul (haRow s)).add
          (PB.finset_sum _ fun t _ => PB.ite_const _ ((PB.const _).mul (hsg 1 t))))
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · have hG : PB fun e : Fin (k + 1) → ℝ =>
            newG mat tr θ (stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e)) (eg e) := by
          unfold newG
          exact ((PB.finset_sum _ fun (s : Fin k) _ => PB.ite_const (cls mat tr s = cls mat tr k)
            ((PB.const (pg θ 0 k s)).mul (hgam s))).add ((PB.const _).mul (haRow k))).add
            (PB.finset_sum _ fun (t : Fin k) _ => PB.ite_const (cls mat tr t = oppClass mat tr k)
              ((PB.const (pg θ 2 k t)).mul (hsg 1 t)))
        have hD : PB fun e : Fin (k + 1) → ℝ =>
            newD mat tr σ (pwFun eφ) θ (stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e)) := by
          unfold newD
          exact (PB.const _).mul ((pb_inp σ hφ θ (u := fun e j => stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e) j 0)
            (fun j => hS j 0) k).sub
            (PB.finset_sum _ fun (u : Fin k) _ => PB.ite_const (cls mat tr u = cls mat tr k)
              ((PB.const (pg θ 0 k u)).mul (hsg 1 u))))
        have e : (fun e => stG mat tr σ (pwFun eφ) (k + 1) θ e (Fin.last k) q)
            = fun e => if q = 0 then newG mat tr θ (stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e)) (eg e)
                else newD mat tr σ (pwFun eφ) θ (stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e)) := by
          funext e
          simp only [stG, Fin.snoc_last]
          fin_cases q <;> simp
        rw [e]
        split_ifs
        · exact hG
        · exact hD
      · have e : (fun e => stG mat tr σ (pwFun eφ) (k + 1) θ e (Fin.castSucc s') q)
            = fun e => stG mat tr σ (pwFun eφ) k (restP θ) (Fin.init e) s' q := by
          funext e
          simp only [stG, Fin.snoc_castSucc]
        rw [e]
        exact hS s' q

lemma pb_sg (hφ : PWF eφ) {k : ℕ} (θ : ParG k) (q : Fin 2) (t : ℕ) :
    PB fun e => sg (stG mat tr σ (pwFun eφ) k θ e) q t := by
  by_cases ht : t < k
  · simpa [sg, dif_pos ht] using pb_stG mat tr σ hφ k θ ⟨t, ht⟩ q
  · simpa [sg, dif_neg ht] using PB.const (m := k) 0

lemma pb_inp_zG (hφ : PWF eφ) {k : ℕ} (θ : ParG k) (a : ℕ) :
    PB fun e => inpM σ (pwFun eφ) θ k a (zG mat tr σ (pwFun eφ) k θ e) :=
  pb_inp σ hφ θ (u := fun e j => stG mat tr σ (pwFun eφ) k θ e j 0) (fun j => pb_stG mat tr σ hφ k θ j 0) a

/-! ### E[f g] on PB functions, Gram-Schmidt in L² -/

/-- The PB functions of ξ ∈ ℝ^u. -/
def pbSub (u : ℕ) : Submodule ℝ ((Fin u → ℝ) → ℝ) where
  carrier := {f | PB f}
  add_mem' := fun ha hb => PB.add ha hb
  zero_mem' := PB.const 0
  smul_mem' := fun c _ hf => (PB.const c).mul hf

/-- B(f, g) = E[f(ξ) g(ξ)], ξ ~ N(0, I_u). -/
def l2FormPB (u : ℕ) : pbSub u →ₗ[ℝ] pbSub u →ₗ[ℝ] ℝ :=
  LinearMap.mk₂ ℝ (fun f g => ∫ ξ, (f : (Fin u → ℝ) → ℝ) ξ * (g : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u))
    (fun f1 f2 g => by
      simp only [Submodule.coe_add, Pi.add_apply, add_mul]
      exact integral_add (PB.integrable_mul f1.2 g.2) (PB.integrable_mul f2.2 g.2))
    (fun c f g => by
      simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul, mul_assoc]
      exact integral_const_mul c _)
    (fun f g1 g2 => by
      simp only [Submodule.coe_add, Pi.add_apply, mul_add]
      exact integral_add (PB.integrable_mul f.2 g1.2) (PB.integrable_mul f.2 g2.2))
    (fun c f g => by
      simp only [Submodule.coe_smul, Pi.smul_apply, smul_eq_mul]
      rw [← integral_const_mul]
      congr 1
      funext ξ
      ring)

lemma l2FormPB_apply {u : ℕ} (f g : pbSub u) :
    l2FormPB u f g = ∫ ξ, (f : (Fin u → ℝ) → ℝ) ξ * (g : (Fin u → ℝ) → ℝ) ξ ∂(stdPi u) := rfl

variable (hφ : PWF eφ)
include hφ

lemma pg_star_chol_pw {K u s t : ℕ} (hs : s < u) (ht : t ≤ s) :
    pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u) 0 s t
      = cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u)) s t := by
  rw [pg_thetaStarGM_stage mat tr σ _ _ (Nat.succ_le_of_lt hs) 0 (Nat.lt_succ_self s) (Nat.lt_succ_of_le ht)]
  show pg (growP (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K s) _) 0 s t = _
  rw [pg_growP_new _ _ 0 (Nat.lt_succ_of_le ht)]
  show cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) s (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K s)) s t = _
  exact cholRec_congr (cls mat tr) s (fun c d hc hd => (gramPW_stage mat tr σ hφ hs.le hc hd).symm) t

lemma pg_star_inv_pw {K u s : ℕ} (hs : s < u) (hu : u < K) (hm : mat u = mat s) :
    pg (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u) 3 s s
      = (cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) u
          (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u)) s s)⁻¹ := by
  rw [pg_thetaStarGM_stage mat tr σ _ _ (Nat.succ_le_of_lt hs) 3 (Nat.lt_succ_self s) (Nat.lt_succ_self s)]
  show pg (growP (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K s) _) 3 s s = _
  rw [pg_growP_new _ _ 3 (Nat.lt_succ_self s)]
  show (if s = s ∧ usedLater mat K s then
    (cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) s (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K s)) s s)⁻¹
    else 0) = _
  rw [if_pos ⟨rfl, ⟨u, Finset.mem_Ioo.2 ⟨hs, hu⟩, hm⟩⟩]
  congr 1
  exact cholRec_congr (cls mat tr) s (fun c d hc hd => (gramPW_stage mat tr σ hφ hs.le hc hd).symm) s

/-- **Gram-Schmidt in L², piecewise nonlinearities.** -/
theorem pivot_sq_eq_pw {K u : ℕ} (hu : u < K)
    (hprev : ∀ s < u, cls mat tr s = cls mat tr u →
      cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u)) s s ≠ 0) :
    ∫ ξ, resStar mat tr σ (pwFun eφ) (pwFun eψ) K u ξ * resStar mat tr σ (pwFun eφ) (pwFun eψ) K u ξ ∂(stdPi u)
      = cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u)) u u ^ 2 := by
  set θ := thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u with hθ
  let X : ℕ → pbSub u := fun a => ⟨fun ξ => inpM σ (pwFun eφ) θ u a (zG mat tr σ (pwFun eφ) u θ ξ),
    pb_inp_zG mat tr σ hφ θ a⟩
  let D : ℕ → pbSub u := fun s => ⟨fun ξ => sg (stG mat tr σ (pwFun eφ) u θ ξ) 1 s, pb_sg mat tr σ hφ θ 1 s⟩
  have hΓ : (fun a b => l2FormPB u (X a) (X b)) = gramG mat tr σ (pwFun eφ) u θ := rfl
  have hgs := gs_bilin (l2FormPB u) (cls mat tr) X D
    (fun f g => by simp only [l2FormPB_apply]; congr 1; funext ξ; ring)
    (fun f => by rw [l2FormPB_apply]; exact integral_nonneg fun ξ => mul_self_nonneg _)
    (u := u) (by rw [hΓ]; exact hprev)
    (fun s hs hc => by
      rw [hΓ]
      apply Subtype.ext
      funext ξ
      simp only [X, D, Submodule.coe_smul, Submodule.coe_sub, Submodule.coe_sum, Pi.smul_apply, Pi.sub_apply,
        Finset.sum_apply, smul_eq_mul]
      rw [sg_dir_rec mat tr σ (pwFun eφ) hs θ ξ,
        pg_star_inv_pw mat tr σ hφ hs hu ((cls_eq_iff mat tr).1 hc).1.symm]
      congr 2
      refine Finset.sum_congr rfl fun t _ => ?_
      rw [hc]
      split_ifs with htc
      · rw [pg_star_chol_pw mat tr σ hφ hs t.isLt.le]
        simp [hθ]
      · simp)
  rw [hΓ] at hgs
  rw [← hgs, l2FormPB_apply]
  congr 1
  funext ξ
  simp only [X, D, Submodule.coe_sub, Submodule.coe_sum, Pi.sub_apply, Finset.sum_apply]
  unfold resStar
  congr 2 <;>
  · refine Finset.sum_congr rfl fun s _ => ?_
    split_ifs <;> simp [hθ]

lemma pb_resStar (K u : ℕ) : PB (resStar mat tr σ (pwFun eφ) (pwFun eψ) K u) := by
  unfold resStar
  exact (pb_inp_zG mat tr σ hφ _ u).sub (PB.finset_sum _ fun s _ => PB.ite_const _
    ((PB.const _).mul (pb_sg mat tr σ hφ _ 1 s)))

/-- **The pivot is nonzero** when the earlier pivots of the class are and the limit residual is nonzero on a set
    of positive Gaussian measure. -/
theorem pivot_ne_pw {K u : ℕ} (hu : u < K)
    (hprev : ∀ s < u, cls mat tr s = cls mat tr u →
      cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u)) s s ≠ 0)
    (hpos : stdPi u {ξ | resStar mat tr σ (pwFun eφ) (pwFun eψ) K u ξ ≠ 0} ≠ 0) :
    cholRec (cls mat tr) (gramG mat tr σ (pwFun eφ) u (thetaStarG mat tr σ (pwFun eφ) (pwFun eψ) K u)) u u ≠ 0 := by
  intro h0
  have hsq := pivot_sq_eq_pw mat tr σ hφ hu hprev
  rw [h0, zero_pow two_ne_zero] at hsq
  have hres := pb_resStar mat tr σ (eψ := eψ) hφ K u
  have hint := hres.integrable_mul hres
  have hz := (integral_eq_zero_iff_of_nonneg (fun ξ => mul_self_nonneg _) hint).1 hsq
  apply hpos
  rw [Filter.EventuallyEq, ae_iff] at hz
  refine measure_mono_null (fun ξ hξ => ?_) hz
  simp only [Set.mem_setOf_eq, Pi.zero_apply] at hξ ⊢
  exact mul_ne_zero hξ hξ

omit hφ

/-! ### Fubini for positivity -/

/-- If A has positive measure, does not depend on coordinate j, and every section along j of S at a point of A has
    positive length, then S has positive measure. -/
theorem stdPi_pos_of_sections {k : ℕ} (j : Fin k) {S A : Set (Fin k → ℝ)} (hS : MeasurableSet S)
    (hA : MeasurableSet A) (hAinv : ∀ ξ x, Function.update ξ j x ∈ A ↔ ξ ∈ A) (hApos : stdPi k A ≠ 0)
    (hsec : ∀ ξ ∈ A, volume {x : ℝ | Function.update ξ j x ∈ S} ≠ 0) : stdPi k S ≠ 0 := by
  cases k with
  | zero => exact j.elim0
  | succ k =>
    have hmp := measurePreserving_piFinSuccAbove (fun _ : Fin (k + 1) => gaussianReal 0 1) j
    set e := MeasurableEquiv.piFinSuccAbove (fun _ : Fin (k + 1) => ℝ) j
    set ν := Measure.pi fun _ : Fin k => gaussianReal 0 1
    have hrepr : ∀ B : Set (Fin (k + 1) → ℝ), MeasurableSet B →
        stdPi (k + 1) B = ∫⁻ y, gaussianReal 0 1 ((fun x : ℝ => (x, y)) ⁻¹' (e.symm ⁻¹' B)) ∂ν := by
      intro B hB
      have h1 : stdPi (k + 1) B = ((gaussianReal 0 1).prod ν) (e.symm ⁻¹' B) := by
        rw [← hmp.measure_preimage_equiv]
        congr 1
        ext ξ
        simp
      rw [h1, Measure.prod_apply_symm (e.symm.measurable hB)]
    have hsecEq : ∀ (B : Set (Fin (k + 1) → ℝ)) (y : Fin k → ℝ), (fun x : ℝ => (x, y)) ⁻¹' (e.symm ⁻¹' B)
        = {x : ℝ | Function.update (j.insertNth (0 : ℝ) y) j x ∈ B} := by
      intro B y
      ext x
      simp only [Set.mem_preimage, Set.mem_setOf_eq, Fin.update_insertNth]
      simp [e, MeasurableEquiv.piFinSuccAbove_symm_apply, Fin.insertNthEquiv]
    intro hS0
    rw [hrepr S hS] at hS0
    have hmS : Measurable fun y => gaussianReal 0 1 ((fun x : ℝ => (x, y)) ⁻¹' (e.symm ⁻¹' S)) :=
      measurable_measure_prodMk_right (e.symm.measurable hS)
    have hzero := (lintegral_eq_zero_iff hmS).1 hS0
    apply hApos
    rw [hrepr A hA]
    refine (lintegral_congr_ae ?_).trans lintegral_zero
    filter_upwards [hzero] with y hy
    simp only [Pi.zero_apply] at hy ⊢
    rw [hsecEq] at hy ⊢
    by_contra hne
    obtain ⟨x0, hx0⟩ := nonempty_of_measure_ne_zero hne
    have hA0 : j.insertNth (0 : ℝ) y ∈ A := (hAinv _ x0).1 hx0
    exact hsec _ hA0 (gaussianReal_absolutelyContinuous' 0 one_ne_zero hy)

/-- A nonconstant affine function is positive on a set of positive length. -/
lemma volume_affine_pos_ne {c b : ℝ} (hc : c ≠ 0) : volume {x : ℝ | 0 < c * x + b} ≠ 0 := by
  rcases lt_or_gt_of_ne hc with h | h
  · have hsub : Set.Iio (-b / c) ⊆ {x : ℝ | 0 < c * x + b} := fun x hx => by
      simp only [Set.mem_Iio] at hx
      simp only [Set.mem_setOf_eq]
      rw [lt_div_iff_of_neg h] at hx
      linarith
    intro h0
    have := measure_mono_null hsub h0
    simp at this
  · have hsub : Set.Ioi (-b / c) ⊆ {x : ℝ | 0 < c * x + b} := fun x hx => by
      simp only [Set.mem_Ioi] at hx
      simp only [Set.mem_setOf_eq]
      rw [div_lt_iff₀ h] at hx
      linarith
    intro h0
    have := measure_mono_null hsub h0
    simp at this

end TensorEngine.Programs.GenX.NonSmooth
