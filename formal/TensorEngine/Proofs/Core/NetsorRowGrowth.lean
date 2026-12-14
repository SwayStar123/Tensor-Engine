/- Every coordinate of a compiled program's limit row map has polynomial growth, and a G-var's coordinate is its pivot
   times its own row coordinate plus a function of polynomial growth that does not read that coordinate
   (`Spec.lead_row`): the shape the positivity of a backward G-var's limit mean square (`Proofs/Core/NetsorBackward`)
   reads. The growth is the master theorem's own local growth at the limit moments (`LocalRegAt.growth`). -/
import TensorEngine.Proofs.Core.NetsorDenote
import TensorEngine.Proofs.Programs.NonSmooth.PB
import TensorEngine.Proofs.Programs.NonSmooth.PivPW
import TensorEngine.Proofs.Programs.Degenerate.FrozenLimit

open MeasureTheory

noncomputable section

namespace TensorEngine.Programs.GenX.NonSmooth

open Finset

lemma PB.comp_pb {r m : ℕ} {g : (Fin r → ℝ) → ℝ} (hg : PB g) {f : Fin r → (Fin m → ℝ) → ℝ}
    (hf : ∀ i, PB (f i)) : PB fun ξ => g fun i => f i ξ := by
  obtain ⟨hgm, Cg, p, hCg, hgb⟩ := hg
  choose hm C q hC hb using hf
  set Ca := ∑ i, C i
  set Q := ∑ i, q i
  have hCa : 0 ≤ Ca := sum_nonneg fun i _ => hC i
  refine ⟨hgm.comp (measurable_pi_iff.2 hm), Cg * (1 + Ca) ^ p, Q * p, by positivity, fun ξ => ?_⟩
  have hv : ‖fun i => f i ξ‖ ≤ Ca * (1 + ‖ξ‖) ^ Q :=
    (pi_norm_le_iff_of_nonneg (by positivity)).2 fun i => by
      rw [Real.norm_eq_abs]
      exact (hb i ξ).trans (bnd_mono ξ (hC i) (single_le_sum (f := C) (fun i _ => hC i) (mem_univ i))
        (single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (mem_univ i)))
  have h1 : 1 + ‖fun i => f i ξ‖ ≤ (1 + Ca) * (1 + ‖ξ‖) ^ Q := by
    have : (1 : ℝ) ≤ (1 + ‖ξ‖) ^ Q := one_le_pow₀ (one_le_one_add_norm ξ)
    nlinarith
  calc |g fun i => f i ξ| ≤ Cg * (1 + ‖fun i => f i ξ‖) ^ p := hgb _
    _ ≤ Cg * ((1 + Ca) * (1 + ‖ξ‖) ^ Q) ^ p := by gcongr
    _ = Cg * (1 + Ca) ^ p * (1 + ‖ξ‖) ^ (Q * p) := by
      rw [mul_pow, ← pow_mul]
      ring

lemma PB.comp_fn {m : ℕ} {f : (Fin m → ℝ) → ℝ} (hf : PB f) {F : ℝ → ℝ} (hF : Continuous F)
    (hb : ∀ y, |F y| ≤ 1 + |y|) : PB fun ξ => F (f ξ) := by
  obtain ⟨hm, C, q, hC, hbd⟩ := hf
  refine ⟨hF.measurable.comp hm, 1 + C, q, by positivity, fun ξ => ?_⟩
  have h1 : (1 : ℝ) ≤ (1 + ‖ξ‖) ^ q := one_le_pow₀ (one_le_one_add_norm ξ)
  calc |F (f ξ)| ≤ 1 + |f ξ| := hb _
    _ ≤ 1 + C * (1 + ‖ξ‖) ^ q := by linarith [hbd ξ]
    _ ≤ (1 + C) * (1 + ‖ξ‖) ^ q := by nlinarith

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
