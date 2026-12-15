/- Every coordinate of a compiled program's limit row map has polynomial growth, and a G-var's coordinate is its pivot
   times its own row coordinate plus a function of polynomial growth that does not read that coordinate (`Lead`): the
   shape the positivity of a backward G-var's limit mean square (`Proofs/Core/NetsorBackward`) reads. The growth is the
   master theorem's own local growth at the limit moments (`LocalRegAt.growth`). A `Lead` row's square, and its product
   with a nonvanishing VJP gate, has a positive integral (`Lead.sq_pos`, `Lead.vjp_pos`). -/
import Mathlib.Algebra.Order.Star.Real
import TensorEngine.Proofs.Core.NetsorReg
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit
import TensorEngine.Proofs.Programs.NonSmooth.NoAtom
import TensorEngine.Proofs.Programs.NonSmooth.PB

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Finset

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ)
  (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) {K : ℕ}

/-- The input maps read at the limit moments are measurable with polynomial growth. -/
def PhiPB (K : ℕ) : Prop :=
  ∀ a < K, PB fun u : Fin a → ℝ => φ a (fun b : Fin a => momStar mat tr σ φ ψ K b) u

/-- Every coordinate of the limit row map's state at a stage within the horizon has polynomial growth. -/
theorem pb_stG_star (hφ : PhiPB mat tr σ φ ψ K) :
    ∀ k, k ≤ K → ∀ (s : Fin k) (q : Fin 2),
      PB fun e => stG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) e s q
  | 0, _, s, _ => s.elim0
  | k + 1, hk, s, q => by
      have hkK : k < K := hk
      set θ := thetaStarG mat tr σ φ ψ K (k + 1) with hθ
      have hrest : restP θ = thetaStarG mat tr σ φ ψ K k := restP_growP _ _
      have hS : ∀ (s : Fin k) (q : Fin 2), PB fun e : Fin (k + 1) → ℝ =>
          stG mat tr σ φ k (restP θ) (Fin.init e) s q := fun s q => by
        rw [hrest]
        exact (pb_stG_star hφ k hkK.le s q).comp_lip (Programs.measurable_init k) (fun a => Programs.norm_init_le a)
      have hsg : ∀ (q : Fin 2) (t : ℕ), PB fun e : Fin (k + 1) → ℝ =>
          sg (stG mat tr σ φ k (restP θ) (Fin.init e)) q t := by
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
          aRow mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e) s := fun s =>
        (heg s).sub (PB.finset_sum _ fun t _ => PB.ite_const _ ((PB.const _).mul (hsg 1 t)))
      have hgam : ∀ s : ℕ, PB fun e : Fin (k + 1) → ℝ =>
          gamRow mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e) s := fun s =>
        (PB.const _).mul (((PB.const _).mul (haRow s)).add
          (PB.finset_sum _ fun t _ => PB.ite_const _ ((PB.const _).mul (hsg 1 t))))
      have hinp : PB fun e : Fin (k + 1) → ℝ =>
          inpM σ φ θ k k (fun j => stG mat tr σ φ k (restP θ) (Fin.init e) j 0) := by
        have hm : (fun b : Fin k => pg θ 4 b b) = fun b : Fin k => momStar mat tr σ φ ψ K b :=
          funext fun b => pg_star4_eq mat tr σ φ ψ (b.isLt.trans (Nat.lt_succ_self k))
        have := (PB.const (m := k + 1) (σ k)).mul
          (PB.comp_pb (g := fun u : Fin k → ℝ => φ k (fun b : Fin k => pg θ 4 b b) u)
            (by rw [hm]; exact hφ k hkK) (fun j => hS j 0))
        simpa [inpM] using this
      refine Fin.lastCases ?_ (fun s' => ?_) s
      · have hG : PB fun e : Fin (k + 1) → ℝ =>
            newG mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e) := by
          unfold newG
          exact ((PB.finset_sum _ fun (s : Fin k) _ => PB.ite_const (cls mat tr s = cls mat tr k)
            ((PB.const (pg θ 0 k s)).mul (hgam s))).add ((PB.const _).mul (haRow k))).add
            (PB.finset_sum _ fun (t : Fin k) _ => PB.ite_const (cls mat tr t = oppClass mat tr k)
              ((PB.const (pg θ 2 k t)).mul (hsg 1 t)))
        have hD : PB fun e : Fin (k + 1) → ℝ =>
            newD mat tr σ φ θ (stG mat tr σ φ k (restP θ) (Fin.init e)) := by
          unfold newD
          exact (PB.const _).mul (hinp.sub
            (PB.finset_sum _ fun (u : Fin k) _ => PB.ite_const (cls mat tr u = cls mat tr k)
              ((PB.const (pg θ 0 k u)).mul (hsg 1 u))))
        have e : (fun e => stG mat tr σ φ (k + 1) θ e (Fin.last k) q)
            = fun e => if q = 0 then newG mat tr θ (stG mat tr σ φ k (restP θ) (Fin.init e)) (eg e)
                else newD mat tr σ φ θ (stG mat tr σ φ k (restP θ) (Fin.init e)) := by
          funext e
          simp only [stG, Fin.snoc_last]
          fin_cases q <;> simp
        rw [e]
        split_ifs
        · exact hG
        · exact hD
      · have e : (fun e => stG mat tr σ φ (k + 1) θ e (Fin.castSucc s') q)
            = fun e => stG mat tr σ φ k (restP θ) (Fin.init e) s' q := by
          funext e
          simp only [stG, Fin.snoc_castSucc]
        rw [e]
        exact hS s' q

/-- A function of polynomial growth that is affine in coordinate `t` with a nonzero slope. -/
def Lead {a : ℕ} (t : Fin a) (f : (Fin a → ℝ) → ℝ) : Prop :=
  PB f ∧ ∀ ξ, ∃ α β : ℝ, α ≠ 0 ∧ ∀ x, f (Function.update ξ t x) = α * x + β

/-- A G-var's coordinate of the limit row is affine in its own row coordinate, with its pivot as the slope. -/
theorem zG_lead (hφ : PhiPB mat tr σ φ ψ K) {k : ℕ} (hk : k ≤ K) (s : Fin k)
    (hc : pg (thetaStarG mat tr σ φ ψ K k) 0 s s ≠ 0) :
    Lead s fun ξ => zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ s := by
  refine ⟨pb_stG_star mat tr σ φ ψ hφ k hk s 0, fun ξ => ?_⟩
  refine ⟨_, zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) ξ s
    - pg (thetaStarG mat tr σ φ ψ K k) 0 s s * ξ s, hc, fun x => ?_⟩
  show zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k) (Function.update ξ s x) s = _
  rw [zG_update_self]
  ring

end TensorEngine.Programs.GenX.NonSmooth

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Programs.GenX.NonSmooth

/-- A nonzero linear form of the row lies in an open set holding 1 with positive probability. -/
theorem stdPi_lin_mem_pos {a : ℕ} {w : Fin a → ℝ} (hw : ∃ j, w j ≠ 0) {U : Set ℝ} (hU : IsOpen U) (h1 : (1 : ℝ) ∈ U) :
    0 < stdPi a {ξ | ∑ j, w j * ξ j ∈ U} := by
  obtain ⟨k0, hk0⟩ := hw
  have hX : Continuous fun ξ : Fin a → ℝ => ∑ k, w k * ξ k :=
    continuous_finsetSum _ fun k _ => continuous_const.mul (continuous_apply k)
  have := isOpenPosMeasure_stdPi a
  refine (hU.preimage hX).measure_pos _ ⟨Pi.single k0 (w k0)⁻¹, ?_⟩
  have : ∑ k, w k * (Pi.single k0 (w k0)⁻¹ : Fin a → ℝ) k = 1 := by
    simp [Pi.single_apply, hk0]
  simpa [Set.mem_preimage, this] using h1

/-- **A row that is affine in a coordinate, times a gate that is not a.e. zero, has a positive second moment.** -/
theorem integral_sq_lead_mul_pos {a : ℕ} (t : Fin a) {dy g : (Fin a → ℝ) → ℝ} (hdy : PB dy) (hg : PB g)
    (hlead : ∀ ξ, ∃ α β : ℝ, α ≠ 0 ∧ ∀ x, dy (Function.update ξ t x) = α * x + β)
    (hgpos : 0 < stdPi a {ξ | g ξ ≠ 0}) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * (dy ξ * g ξ)) * (c * (dy ξ * g ξ)) ∂(stdPi a) := by
  have hf : PB fun ξ => c * (dy ξ * g ξ) := (PB.const c).mul (hdy.mul hg)
  rw [integral_pos_iff_support_of_nonneg (fun ξ => mul_self_nonneg _) (hf.integrable_mul hf)]
  have hnull := stdPi_zero_null_of_affine t hdy.1 hlead
  refine lt_of_lt_of_le ?_ (measure_mono (t := Function.support fun ξ => (c * (dy ξ * g ξ)) * (c * (dy ξ * g ξ)))
    (s := {ξ | g ξ ≠ 0} \ {ξ | dy ξ = 0}) fun ξ hξ => ?_)
  · rwa [measure_sdiff_null hnull]
  · obtain ⟨h1, h2⟩ := hξ
    simp only [Function.mem_support, ne_eq, mul_self_eq_zero, mul_eq_zero, not_or]
    exact ⟨hc, h2, h1⟩

/-- A VJP of a row that is affine in a coordinate, at a nonzero linear form of the row. -/
theorem integral_sq_lead_vjp_pos {a : ℕ} (t : Fin a) {dy : (Fin a → ℝ) → ℝ} (hdy : PB dy)
    (hlead : ∀ ξ, ∃ α β : ℝ, α ≠ 0 ∧ ∀ x, dy (Function.update ξ t x) = α * x + β) (k : Kernel) {w : Fin a → ℝ}
    (hw : ∃ j, w j ≠ 0) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * k.vjp (dy ξ) (∑ j, w j * ξ j)) * (c * k.vjp (dy ξ) (∑ j, w j * ξ j)) ∂(stdPi a) := by
  have hX : Continuous fun ξ : Fin a → ℝ => ∑ j, w j * ξ j :=
    continuous_finsetSum _ fun j _ => continuous_const.mul (continuous_apply j)
  have hgm : Measurable fun ξ : Fin a → ℝ => k.vjp 1 (∑ j, w j * ξ j) :=
    (Kernel.vjp_measurable k).comp (measurable_const.prodMk hX.measurable)
  have hgb : PB fun ξ : Fin a → ℝ => k.vjp 1 (∑ j, w j * ξ j) := by
    refine ⟨hgm, 1 + ∑ j, |w j|, 1, by positivity, fun ξ => ?_⟩
    have h1 := Kernel.vjp_abs k 1 (∑ j, w j * ξ j)
    have hξ := norm_nonneg ξ
    have hW : 0 ≤ ∑ j, |w j| := Finset.sum_nonneg fun j _ => abs_nonneg _
    have hXb : |∑ j, w j * ξ j| ≤ (∑ j, |w j|) * ‖ξ‖ := by
      calc |∑ j, w j * ξ j| ≤ ∑ j, |w j * ξ j| := Finset.abs_sum_le_sum_abs _ _
        _ ≤ ∑ j, |w j| * ‖ξ‖ := Finset.sum_le_sum fun j _ => by
            rw [abs_mul]
            exact mul_le_mul_of_nonneg_left (by simpa using norm_le_pi_norm ξ j) (abs_nonneg _)
        _ = (∑ j, |w j|) * ‖ξ‖ := (Finset.sum_mul _ _ _).symm
    rw [abs_one, one_mul] at h1
    rw [pow_one]
    nlinarith [mul_nonneg hW hξ]
  have hpos : 0 < stdPi a {ξ | k.vjp 1 (∑ j, w j * ξ j) ≠ 0} := by
    obtain ⟨U, hU, h1, hne⟩ := Kernel.gate_open k
    exact lt_of_lt_of_le (stdPi_lin_mem_pos hw hU h1) (measure_mono fun ξ hξ => hne _ hξ)
  have := integral_sq_lead_mul_pos t hdy hgb hlead hpos hc
  simp_rw [Kernel.vjp_mul k (dy _)]
  exact this

theorem Lead.sq_pos {a : ℕ} {t : Fin a} {f : (Fin a → ℝ) → ℝ} (h : Lead t f) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * f ξ) * (c * f ξ) ∂(stdPi a) := by
  have := integral_sq_lead_mul_pos t h.1 (PB.const 1) h.2 (g := fun _ => 1) (by simp) hc
  simpa using this

theorem Lead.vjp_pos {a : ℕ} {t : Fin a} {f : (Fin a → ℝ) → ℝ} (h : Lead t f) (k : Kernel) {w : Fin a → ℝ}
    (hw : ∃ j, w j ≠ 0) {c : ℝ} (hc : c ≠ 0) :
    0 < ∫ ξ, (c * k.vjp (f ξ) (∑ j, w j * ξ j)) * (c * k.vjp (f ξ) (∑ j, w j * ξ j)) ∂(stdPi a) :=
  integral_sq_lead_vjp_pos t h.1 h.2 k hw hc

end TensorEngine.Core.Netsor
