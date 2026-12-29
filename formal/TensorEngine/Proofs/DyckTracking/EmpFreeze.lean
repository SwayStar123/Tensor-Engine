/- Freeze every regression and scale at the observed sample, all the way
   back to the empty prefix. A single parameter value is used throughout. -/
import TensorEngine.Proofs.DyckTracking.EmpStop

open MeasureTheory ProbabilityTheory Finset Filter Real Matrix
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal.Forward GenX

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k p q s : ℕ}
  {R : WithTop ℝ} {U : Usage C M 0} {x : Sample U K R k} {A η Mo : ℝ} {a : C}
  {G : ∀ j, Row j → Jet p}

/-- Compose the single-row Gaussian kernels fitted to the actual resampling run.
This recursion never refits on the synthetic row. -/
def frozen : ∀ {k}, Sample U K R k → (Row k → ℝ) → ℝ
  | 0, _, f => f 0
  | _+1, x, f => frozen x.prev (kernel (center x.prev) (sigma x.prev) f)

/-- A parameter realizes the backward kernels on the given sample. -/
def Matches (G : ∀ j, Row j → Jet p) (z : Param p) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | j+1, x =>
    kernel (center x.prev) (sigma x.prev) (fun u => G (j+1) u (base p) z) = (fun u => G j u (base p) z) ∧
      Matches G z x.prev

/-- Only steps of the observed output class need to pass the diagnostics. -/
def Safe (a : C) (s q : ℕ) (A Mo η : ℝ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | j+1, x => (U.skeleton.outputClass j = a → Guard x.prev s q A Mo η) ∧ Safe a s q A Mo η x.prev

/-- All parameters are tested on the same good columns. -/
def Quiet (a : C) (G : ∀ j, Row j → Jet p) (η : ℝ) : ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | j+1, x => (U.skeleton.outputClass j = a → x.e ∉ event x.i (G (j+1)) η) ∧ Quiet a G η x.prev

structure Chain (U : Usage C M 0) (a : C) (k : ℕ) (A : ℝ) (q : ℕ) (G : ∀ j, Row j → Jet p) : Prop where
  regular : ∀ j < k, PFam A q (G (j+1))
  reads : ∀ j < k, ∀ z, inside z → Reads U a fun u => G (j+1) u (base p) z

variable (i : Region U K R)

omit [Fintype C] [DecidableEq C] [Nonempty C] in
lemma Chain.prev (h : Chain U a (k+1) A q G) : Chain U a k A q G :=
  ⟨fun j hj => h.regular j (hj.trans (Nat.lt_succ_self _)),
    fun j hj => h.reads j (hj.trans (Nat.lt_succ_self _))⟩

lemma Matches.value {z : Param p} (hm : Matches G z x) :
    frozen x (fun u => G k u (base p) z) = G 0 0 (base p) z := by
  induction k with
  | zero => rfl
  | succ k ih =>
    obtain ⟨he, ht⟩ := hm
    rw [frozen, he]
    exact ih ht

private lemma inactive {y : Sample U K R (k+1)} {f : Row (k+1) → ℝ}
    (hr : Reads U a f) (hn : U.skeleton.outputClass k ≠ a) :
    emp y a f = emp y.prev a (kernel (center y.prev) (sigma y.prev) f) := by
  rw [kernel_inactive hr hn]
  exact winAvg_congr _ fun j _ => by
    rw [rows_prev]
    apply hr
    intro l
    cases l using Fin.lastCases with
    | last => exact fun hl => absurd hl hn
    | cast => simp [append]

theorem telescope (hg : Chain U a k A q G) (hη : 0 < η) (hs : Safe a s q A Mo η x)
    (hquiet : Quiet a G η x) {z : Param p} (hz : inside z) (hm : Matches G z x) :
    |emp x a (fun u => G k u (base p) z) - frozen x (fun u => G k u (base p) z)| ≤
      k * (2 * (η * floorScale x.i a)) := by
  rw [hm.value]
  induction k with
  | zero => simp [emp_zero]
  | succ k ih =>
    obtain ⟨hstep, hprev⟩ := hs
    obtain ⟨hgood, hq⟩ := hquiet
    obtain ⟨he, ht⟩ := hm
    have hh := ih hg.prev hprev hq ht
    rw [Nat.cast_succ, add_mul, one_mul, add_comm ((k:ℝ)*_)]
    refine (abs_sub_le _ (emp x.prev a fun u => G k u (base p) z) _).trans (add_le_add ?_ hh)
    rw [← he]
    by_cases hac : U.skeleton.outputClass k = a
    · subst a
      exact (hstep rfl).local_error (hg.regular k (Nat.lt_succ_self _))
        (hg.reads k (Nat.lt_succ_self _)) (hgood rfl) z hz
    · rw [inactive (y := x) (hg.reads k (Nat.lt_succ_self _) z hz) hac, sub_self, abs_zero]
      exact mul_nonneg (by norm_num) (mul_nonneg hη.le (floor_pos _ _).le)

theorem stopped_chain (h : FreeReusable U K) (hk : k ≤ K) (hg : Chain U a k A q G)
    (hη : 0 < η) (s : ℕ) (Mo : ℝ) :
    seedLaw i k {e | Safe a s q A Mo η (⟨i,e⟩ : Sample U K R k) ∧ ¬ Quiet a G η (⟨i,e⟩ : Sample U K R k)} ≤
      k * cost p s η Mo (least i) := by
  induction k with
  | zero => simp [Quiet]
  | succ k ih =>
    let S := {e : StageSeed i k | Safe a s q A Mo η (⟨i,e⟩ : Sample U K R k) ∧
      ¬ Quiet a G η (⟨i,e⟩ : Sample U K R k)}
    let E := if U.skeleton.outputClass k = a then
      event i (G (k+1)) η ∩ initCol ⁻¹' {e | Guard (⟨i,e⟩ : Sample U K R k) s q A Mo η} else ∅
    have hE : seedLaw i (k+1) E ≤ cost p s η Mo (least i) := by
      unfold E
      split
      · rename_i he
        subst a
        exact stopped_step h hk i hη (hg.regular _ (Nat.lt_succ_self _))
          (hg.reads _ (Nat.lt_succ_self _)) s Mo
      · simp
    rw [Nat.cast_succ, add_mul, one_mul]
    refine le_trans (measure_mono (t := (initCol ⁻¹' S) ∪ E) ?_) ((measure_union_le _ _).trans
      (add_le_add ((seedLaw_initCol_le i S).trans (ih (Nat.le_of_succ_le hk) hg.prev)) hE))
    rintro e ⟨⟨hguard, hs⟩, hn⟩
    by_cases hp : Quiet a G η (⟨i,initCol e⟩ : Sample U K R k)
    · right
      have hh : ¬ (U.skeleton.outputClass k = a → e ∉ event i (G (k+1)) η) :=
        fun he => hn ⟨he, hp⟩
      push Not at hh
      rw [show E = _ from ite_eq_left hh.1]
      exact ⟨hh.2, hguard hh.1⟩
    · exact Or.inl ⟨hs, hp⟩

/-- Every-order, class-floor tracking of the fully frozen recursion up to the
predictable diagnostics, simultaneously for all realized cube parameters. -/
theorem frozen_tail (h : FreeReusable U K) (hk : k ≤ K) (hg : Chain U a k A q G)
    (hη : 0 < η) (s : ℕ) (Mo : ℝ) :
    seedLaw i k {e | let y : Sample U K R k := ⟨i,e⟩
      Safe a s q A Mo η y ∧ ∃ z, inside z ∧ Matches G z y ∧
        k * (2 * (η * floorScale i a)) <
          |emp y a (fun u => G k u (base p) z) - frozen y (fun u => G k u (base p) z)|} ≤
      k * cost p s η Mo (least i) := by
  refine (measure_mono ?_).trans (stopped_chain i h hk hg hη s Mo)
  rintro e ⟨hs, z, hz, hm, hbad⟩
  exact ⟨hs, fun hq => hbad.not_ge (telescope hg hη hs hq hz hm)⟩

end TensorEngine.DyckTracking.Empirical
