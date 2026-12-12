import TensorEngine.Proofs.BorelFeedback.VarDim.RankSurrogate
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowSeedAdmission

open Filter MeasureTheory Finset
open scoped Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim.RankPath

open Programs Programs.Measurable

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
    {P : Program C M L} {I : Type} [TopologicalSpace I] {T : RankPath P K I} {a : I}

structure Ready (T : RankPath P K I) (a : I) (k : ℕ) : Prop where
  rows : LawSweep (T.law a k) a
  coeff : T.PriorCoefficients a k
  theta : ContinuousAt (fun b => (P.pop (T.scale b) k).θ) a

abbrev input (T : RankPath P K I) (k : ℕ) (b : I) (j : ℕ) :=
  inp (T.scale b).σ (P.freeze (T.scale b)) k j

abbrev gram (T : RankPath P K I) (k : ℕ) (b : I) :=
  popGram (T.scale b).σ (P.freeze (T.scale b)) (P.pop (T.scale b) k).law

abbrev residual (T : RankPath P K I) (k : ℕ) (b : I) :=
  resStar P.mat P.tr (T.scale b).σ (P.freeze (T.scale b)) (P.pop (T.scale b) k).law

abbrev mean (T : RankPath P K I) (k : ℕ) (b : I) :=
  meanStar P.mat P.tr (T.scale b).σ (P.freeze (T.scale b)) (T.scale b).γ (P.pop (T.scale b) k).law

private lemma input_eq (T : RankPath P K I) (k : ℕ) (b : I) (j : ℕ) (u : Row k) :
    T.input k b j u = (T.scale b).σ j * gateAt P j (u,(P.pop (T.scale b) k).θ) := by
  unfold input
  rw [← windowSeedGate_population]
  unfold windowSeedGate gateAt
  split_ifs <;> simp

lemma measurable_input (T : RankPath P K I) (hk : k < K) (b : I) (j : ℕ) :
    Measurable (T.input k b j) := by
  have hh : P.zeroOsc (T.scale b) (gateAt P j (k := k)) :=
    lifted_window_gate_admitted (T.valid b) hk j
  simp_rw [show T.input k b j = _ from funext (T.input_eq k b j)]
  exact measurable_const.mul (hh.1.comp (measurable_id.prodMk measurable_const))

lemma Ready.input (h : T.Ready a k) (hk : k < K) (j : ℕ) :
    Sweep (T.law a k a) a (fun b u => T.input k b j (T.recover a k b u)) := by
  simp_rw [input_eq]
  exact (Sweep.parameter (T.sigma j).continuousAt).mul
    (T.observable a hk.le h.coeff h.theta rfl (lifted_window_gate_admitted (T.valid a) hk j))
    (h.rows.moments a)

lemma Ready.gram (h : T.Ready a k) (hk : k < K) : ContinuousAt (T.gram k) a := by
  refine continuousAt_pi.2 fun i => continuousAt_pi.2 fun j => ?_
  exact T.moving_integral a hk.le h.rows
    (fun b => (T.measurable_input hk b i).mul (T.measurable_input hk b j))
    ((h.input hk i).mul (h.input hk j) (h.rows.moments a))

lemma retained_det_ne_zero (T : RankPath P K I) (a : I) (hk : k < K) (w : Fin (2*M)) :
    detF (P.keep (T.scale a) k w) (T.gram k a) ≠ 0 :=
  (isUnit_det_gramMat_retained (valid_population_inp_memLp (T.valid a) hk) subset_rfl).ne_zero

lemma Ready.coef (h : T.Ready a k) (hk : k < K) :
    ContinuousAt (fun b => P.coef (T.scale b) k) a := by
  have he (b : I) : P.coef (T.scale b) k =
      solveMat (T.gram k b) (P.keep (T.scale a) k (cls P.mat P.tr k)) (fun j => T.gram k b j k) := by
    rw [T.keep a b k hk]
    rfl
  simp_rw [he]
  refine continuousAt_pi.2 fun j => continuousAt_solveMat_of (h.gram hk) (T.retained_det_ne_zero a hk _) ?_ j
  exact fun i => continuousAt_pi.1 (continuousAt_pi.1 (h.gram hk) i) k

lemma Ready.pivot (h : T.Ready a k) (hk : k < K) :
    ContinuousAt (fun b => P.pivot (T.scale b) k) a := by
  have he (b : I) : P.pivot (T.scale b) k =
      qF (P.keep (T.scale a) k (cls P.mat P.tr k)) k (T.gram k b) := by
    rw [T.keep a b k hk]
    exact qStar_eq_qF (valid_population_inp_memLp (T.valid b) hk)
  simp_rw [he]
  exact (continuousAt_qF _ (T.retained_det_ne_zero a hk _) k).comp (h.gram hk)

lemma Ready.coord (h : T.Ready a k) (hk : k < K) {w : Fin (2*M)} {i : ℕ}
    (hi : i ∈ P.keep (T.scale a) k w) :
    Sweep (T.law a k a) a (fun b u => eg (T.recover a k b u) i) := by
  have hi' := (mem_keep_iff_positive_of_memLp (valid_jointBorel (T.valid a))
    (fun j hj => valid_population_inp_memLp (T.valid a) hj) hk).1 hi
  let l : Fin k := ⟨i,hi'.1⟩
  have hm : l ∈ P.pos (T.scale a) k := mem_filter.2 ⟨mem_univ _,hi'.2.2⟩
  exact T.observable a hk.le h.coeff h.theta rfl (positive_eg_osc hm)

private lemma residual_eq (T : RankPath P K I) (a : I) (hk : k < K) (b : I) (u : Row k) :
    T.residual k b u = T.input k b k u + (-1) * ∑ j ∈ P.keep (T.scale a) k (cls P.mat P.tr k),
      P.coef (T.scale b) k j * T.input k b j u := by
  rw [T.keep a b k hk,neg_one_mul,← sub_eq_add_neg]
  rfl

lemma Ready.residual (h : T.Ready a k) (hk : k < K) :
    Sweep (T.law a k a) a (fun b u => T.residual k b (T.recover a k b u)) := by
  simp_rw [T.residual_eq a hk]
  have hm := h.rows.moments a
  exact (h.input hk k).add ((Sweep.parameter continuousAt_const).mul (Sweep.sum _
    (fun j _ => (Sweep.parameter (continuousAt_pi.1 (h.coef hk) j)).mul (h.input hk j) hm) hm) hm) hm

lemma Ready.stein (h : T.Ready a k) (hk : k < K) :
    ContinuousAt (fun b => P.stein (T.scale b) k) a := by
  let U := P.keep (T.scale a) k (oppClass P.mat P.tr k)
  let Y (b : I) (i : ℕ) := if i ∈ U then (T.scale b).γ k *
    ∫ u, eg u i * T.residual k b u ∂(P.pop (T.scale b) k).law else 0
  have he (b : I) : P.stein (T.scale b) k = solveMat (T.gram k b) U (Y b) := by
    have hu : U = P.keep (T.scale b) k (oppClass P.mat P.tr k) := T.keep a b k hk _
    rw [hu]
    unfold Program.stein dStar
    apply solveMat_congr (fun _ _ _ _ => rfl)
    intro i hi
    have hi' : i ∈ U := by rw [hu]; exact hi
    simp only [Y,if_pos hi',residual]
  simp_rw [he]
  refine continuousAt_pi.2 fun j => continuousAt_solveMat_of (h.gram hk) (T.retained_det_ne_zero a hk _) ?_ j
  intro i
  by_cases hi : i ∈ U
  · simp only [Y,if_pos hi]
    apply (T.gamma k).continuousAt.mul
    have hm (b : I) : Measurable (T.residual k b) := by
      rw [show T.residual k b = _ from funext (T.residual_eq a hk b)]
      exact (T.measurable_input hk b k).add (measurable_const.mul
        (Finset.measurable_sum _ fun j _ => measurable_const.mul (T.measurable_input hk b j)))
    exact T.moving_integral a hk.le h.rows (fun b => (measurable_eg k i).mul (hm b))
      ((h.coord hk hi).mul (h.residual hk) (h.rows.moments a))
  · simp only [Y,if_neg hi]
    exact continuousAt_const

lemma Ready.mean (h : T.Ready a k) (hk : k < K) :
    Sweep (T.law a k a) a (fun b u => T.mean k b (T.recover a k b u)) := by
  have he (b : I) (u : Row k) : T.mean k b u =
      (∑ j ∈ P.keep (T.scale a) k (cls P.mat P.tr k), P.coef (T.scale b) k j * eg u j) +
      (∑ j ∈ P.keep (T.scale a) k (oppClass P.mat P.tr k), P.stein (T.scale b) k j * T.input k b j u) := by
    simp_rw [T.keep a b k hk]
    rfl
  simp_rw [he]
  have hm := h.rows.moments a
  exact (Sweep.sum _ (fun j hj =>
    (Sweep.parameter (continuousAt_pi.1 (h.coef hk) j)).mul (h.coord hk hj) hm) hm).add
    (Sweep.sum _ (fun j _ =>
      (Sweep.parameter (continuousAt_pi.1 (h.stein hk) j)).mul (h.input hk j) hm) hm) hm

end TensorEngine.BorelFeedback.VarDim.RankPath
