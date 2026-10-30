/- Measurability of the trained stack's tensors: every quantity is a continuous function (the RMS norm with ε > 0) of
   the input, the init matrices, the steps and the grown parts, so it is a.e.-strongly measurable when those are. Used
   for the integrability of the truncated quantities in the alpha = 1/2 argument (which integrates the change recursion)
   and in the witness. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Net

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules

/-! ### continuity of the executed ops -/

section Cont

variable {α : Type*} [TopologicalSpace α]

theorem cont_linear {m nn : ℕ} (k : ℝ) {W : α → Fin m → Fin nn → ℝ} {x : α → Fin nn → ℝ} (hW : Continuous W)
    (hx : Continuous x) : Continuous fun a => Ops.linear k (W a) (x a) := by
  refine continuous_pi fun i => ?_
  simp only [Ops.linear_apply]
  refine Continuous.mul (continuous_finset_sum _ fun j _ => ?_) continuous_const
  exact ((continuous_apply j).comp ((continuous_apply i).comp hW)).mul ((continuous_apply j).comp hx)

theorem cont_ms {n : ℕ} : Continuous fun x : Fin n → ℝ => ms n x := by
  simp only [ms, Ops.meanSquare_eq]
  exact (continuous_finset_sum _ fun j _ => (continuous_apply j).pow 2).div_const _

theorem cont_rmsnorm {n : ℕ} {eps : ℝ} (heps : 0 < eps) : Continuous fun x : Fin n → ℝ => Ops.rmsnorm eps x := by
  refine continuous_pi fun i => ?_
  have e : (fun x : Fin n → ℝ => Ops.rmsnorm eps x i) = fun x => x i / Real.sqrt (Ops.meanSquare n x + eps) :=
    funext fun x => Ops.rmsnorm_apply eps x i
  show Continuous fun x : Fin n → ℝ => Ops.rmsnorm eps x i
  rw [e]
  refine (continuous_apply i).div (Real.continuous_sqrt.comp (cont_ms.add continuous_const)) fun x => ?_
  have := Ops.meanSquare_nonneg n x
  exact (Real.sqrt_pos.2 (by linarith)).ne'

theorem cont_reluV {n : ℕ} : Continuous fun a : Fin n → ℝ => reluV a := by
  refine continuous_pi fun i => ?_
  simp only [reluV, Ops.relu]
  exact (continuous_apply i).max continuous_const

theorem cont_propSum {n : ℕ} : Continuous fun d : Fin 4 → Fin n → ℝ => propSum d := by
  unfold propSum; fun_prop

theorem cont_inGrown {n : ℕ} {v : α → Fin n → ℝ} (hv : Continuous v) : Continuous fun a => inGrown (v a) := by
  refine continuous_pi fun c => ?_
  by_cases hc : c = 3
  · simp only [inGrown, hc, if_true]; exact hv
  · simp only [inGrown, hc, if_false]; exact continuous_const

theorem cont_normChg {n : ℕ} {eps : ℝ} (heps : 0 < eps) {x : α → Fin n → ℝ} {dx : α → Fin 4 → Fin n → ℝ}
    (hx : Continuous x) (hdx : Continuous dx) : Continuous fun a => normChg eps (x a) (dx a) := by
  refine continuous_pi fun c => continuous_pi fun i => ?_
  simp only [normChg]
  refine Continuous.sub ?_ ?_
  · exact (continuous_apply i).comp ((cont_rmsnorm heps).comp (continuous_pi fun j =>
      ((continuous_apply j).comp hx).add ((continuous_apply j).comp ((continuous_apply c).comp hdx))))
  · exact (continuous_apply i).comp ((cont_rmsnorm heps).comp hx)

theorem cont_reluChg {n : ℕ} {x : α → Fin n → ℝ} {dx : α → Fin 4 → Fin n → ℝ} (hx : Continuous x)
    (hdx : Continuous dx) : Continuous fun a => reluChg (x a) (dx a) := by
  refine continuous_pi fun c => continuous_pi fun i => ?_
  simp only [reluChg, Ops.relu]
  exact ((((continuous_apply i).comp hx).add ((continuous_apply i).comp ((continuous_apply c).comp hdx))).max
    continuous_const).sub (((continuous_apply i).comp hx).max continuous_const)

theorem cont_linChg {m nn : ℕ} (k : ℝ) {W0 G ΔW : α → Fin m → Fin nn → ℝ} {x : α → Fin nn → ℝ}
    {dx : α → Fin 4 → Fin nn → ℝ} (h0 : Continuous W0) (hG : Continuous G) (hΔ : Continuous ΔW) (hx : Continuous x)
    (hdx : Continuous dx) : Continuous fun a => linChg k (W0 a) (G a) (ΔW a) (x a) (dx a) := by
  have hd : ∀ c, Continuous fun a => dx a c := fun c => (continuous_apply c).comp hdx
  refine continuous_pi fun c => ?_
  fin_cases c
  · refine continuous_pi fun i => ?_
    simp only [linChg]
    exact (((continuous_apply i).comp (cont_linear k hΔ hx)).add ((continuous_apply i).comp
      (cont_linear k hΔ (hd 0)))).add ((continuous_apply i).comp (cont_linear k hG (hd 0)))
  · refine continuous_pi fun i => ?_
    simp only [linChg]
    exact (((continuous_apply i).comp (cont_linear k h0 (hd 1))).add ((continuous_apply i).comp
      (cont_linear k hG (hd 1)))).add ((continuous_apply i).comp (cont_linear k h0 (hd 0)))
  · refine continuous_pi fun i => ?_
    simp only [linChg]
    exact (((continuous_apply i).comp (cont_linear k h0 (hd 2))).add ((continuous_apply i).comp
      (cont_linear k h0 (hd 3)))).add continuous_const
  · refine continuous_pi fun i => ?_
    simp only [linChg]
    exact (((continuous_apply i).comp (cont_linear k hG (hd 2))).add ((continuous_apply i).comp
      (cont_linear k hG (hd 3)))).add continuous_const

end Cont

/-! ### the block as a continuous map of its matrices and the stream -/

section Step

variable {n m : ℕ}

/-- A block's matrices: W_a's init, grown part, step; W_b's. -/
abbrev BMats (n m : ℕ) :=
  ((Fin m → Fin n → ℝ) × (Fin m → Fin n → ℝ) × (Fin m → Fin n → ℝ)) ×
  ((Fin n → Fin m → ℝ) × (Fin n → Fin m → ℝ) × (Fin n → Fin m → ℝ))

/-- Block's change map: (matrices, x, v) ↦ the four channel changes of its output. -/
noncomputable def blkDB (kA kB eps : ℝ) (p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ)) : Fin 4 → Fin n → ℝ :=
  let u := Ops.rmsnorm eps p.2.1
  let a := Ops.linear kA p.1.1.1 u
  linChg kB p.1.2.1 p.1.2.2.1 p.1.2.2.2 (reluV a)
    (reluChg a (linChg kA p.1.1.1 p.1.1.2.1 p.1.1.2.2 u (normChg eps p.2.1 (inGrown p.2.2))))

/-- Block's base-point output. -/
noncomputable def blkB (kA kB eps : ℝ) (p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ)) : Fin n → ℝ :=
  Ops.linear kB p.1.2.1 (reluV (Ops.linear kA p.1.1.1 (Ops.rmsnorm eps p.2.1)))

theorem cont_blkDB (kA kB : ℝ) {eps : ℝ} (heps : 0 < eps) : Continuous (blkDB (n := n) (m := m) kA kB eps) := by
  unfold blkDB
  have hu : Continuous fun p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ) => Ops.rmsnorm eps p.2.1 :=
    (cont_rmsnorm heps).comp (continuous_fst.comp continuous_snd)
  have hA0 : Continuous fun p : BMats n m × (Fin n → ℝ) × (Fin n → ℝ) => p.1.1.1 :=
    continuous_fst.comp (continuous_fst.comp continuous_fst)
  have ha := cont_linear kA hA0 hu
  refine cont_linChg kB (continuous_fst.comp (continuous_snd.comp continuous_fst))
    (continuous_fst.comp (continuous_snd.comp (continuous_snd.comp continuous_fst)))
    (continuous_snd.comp (continuous_snd.comp (continuous_snd.comp continuous_fst))) (cont_reluV.comp ha)
    (cont_reluChg ha (cont_linChg kA hA0
      (continuous_fst.comp (continuous_snd.comp (continuous_fst.comp continuous_fst)))
      (continuous_snd.comp (continuous_snd.comp (continuous_fst.comp continuous_fst))) hu
      (cont_normChg heps (continuous_fst.comp continuous_snd)
        (cont_inGrown (continuous_snd.comp continuous_snd)))))

theorem cont_blkB (kA kB : ℝ) {eps : ℝ} (heps : 0 < eps) : Continuous (blkB (n := n) (m := m) kA kB eps) := by
  unfold blkB
  exact cont_linear kB (continuous_fst.comp (continuous_snd.comp continuous_fst))
    (cont_reluV.comp (cont_linear kA (continuous_fst.comp (continuous_fst.comp continuous_fst))
      ((cont_rmsnorm heps).comp (continuous_fst.comp continuous_snd))))

end Step

/-! ### measurability of the net's tensors -/

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)]
variable {d0 n m d3 : ℝ → ℕ}

/-- Every layer's init matrix, step and grown part and the input are a.e.-strongly measurable (as matrices). -/
def LayMeas {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) : Prop :=
  ∀ N, AEStronglyMeasurable (fun ω => L.W0' N ω) volume ∧ AEStronglyMeasurable (L.G N) volume ∧
    AEStronglyMeasurable (L.ΔW N) volume

structure PNMeas (M : PNNet Ω d0 n m d3) : Prop where
  hX : ∀ N, AEStronglyMeasurable (M.X0 N) volume
  hE : LayMeas M.We
  hA : ∀ l, LayMeas (M.Wa l)
  hB : ∀ l, LayMeas (M.Wb l)
  hO : LayMeas M.Wo

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

/-- Block l's matrices at a draw. -/
def mats (l : ℕ) (N : ℝ) (ω : Ω N) : BMats (n N) (m N) :=
  (((M.Wa l).W0' N ω, (M.Wa l).G N ω, (M.Wa l).ΔW N ω), ((M.Wb l).W0' N ω, (M.Wb l).G N ω, (M.Wb l).ΔW N ω))

theorem db_eq (N : ℝ) (ω : Ω N) (l : ℕ) :
    M.db N ω l = blkDB ((M.Wa l).kf N) ((M.Wb l).kf N) M.eps (M.mats l N ω, M.xs N ω l, M.ss N ω l) := rfl

theorem b_eq (N : ℝ) (ω : Ω N) (l : ℕ) :
    M.b N ω l = blkB ((M.Wa l).kf N) ((M.Wb l).kf N) M.eps (M.mats l N ω, M.xs N ω l, M.ss N ω l) := rfl

theorem aesm_mats (H : PNMeas M) (l : ℕ) (N : ℝ) : AEStronglyMeasurable (M.mats l N) volume :=
  (((H.hA l N).1.prodMk ((H.hA l N).2.1.prodMk (H.hA l N).2.2))).prodMk
    ((H.hB l N).1.prodMk ((H.hB l N).2.1.prodMk (H.hB l N).2.2))

theorem state_zero (N : ℝ) (ω : Ω N) :
    M.state N ω 0 = (M.emb N ω, fun i => M.demb N ω 0 i + M.demb N ω 1 i + propSum (M.demb N ω) i) := rfl

theorem state_succ (N : ℝ) (ω : Ω N) (l : ℕ) :
    M.state N ω (l + 1) =
      ((fun i => (M.state N ω l).1 i + M.kres N * blkB ((M.Wa l).kf N) ((M.Wb l).kf N) M.eps
          (M.mats l N ω, M.state N ω l) i),
       (fun i => (M.state N ω l).2 i + M.kres N * (blkDB ((M.Wa l).kf N) ((M.Wb l).kf N) M.eps
          (M.mats l N ω, M.state N ω l) 0 i + blkDB ((M.Wa l).kf N) ((M.Wb l).kf N) M.eps
          (M.mats l N ω, M.state N ω l) 1 i + propSum (blkDB ((M.Wa l).kf N) ((M.Wb l).kf N) M.eps
          (M.mats l N ω, M.state N ω l)) i))) := rfl

theorem aesm_state (H : PNMeas M) (heps : 0 < M.eps) (N : ℝ) :
    ∀ l, AEStronglyMeasurable (fun ω => M.state N ω l) volume
  | 0 => by
    have he := (cont_linear (M.We.kf N) continuous_fst continuous_snd).comp_aestronglyMeasurable
        ((H.hE N).1.prodMk (H.hX N))
    have hd := (cont_linChg (M.We.kf N) (continuous_fst.comp continuous_fst)
        (continuous_fst.comp (continuous_snd.comp continuous_fst))
        (continuous_snd.comp (continuous_snd.comp continuous_fst)) continuous_snd
        (continuous_const (y := fun (_ : Fin 4) (_ : Fin (d0 N)) => (0 : ℝ)))).comp_aestronglyMeasurable
        (((H.hE N).1.prodMk ((H.hE N).2.1.prodMk (H.hE N).2.2)).prodMk (H.hX N))
    have hs : Continuous fun D : Fin 4 → Fin (n N) → ℝ => fun i => D 0 i + D 1 i + (D 2 i + D 3 i) := by fun_prop
    refine (he.prodMk (hs.comp_aestronglyMeasurable hd)).congr (ae_of_all _ fun ω => ?_)
    beta_reduce; rw [M.state_zero N ω]
    rfl
  | l + 1 => by
    have ih := aesm_state H heps N l
    have hp : AEStronglyMeasurable (fun ω => (M.mats l N ω, M.state N ω l)) volume := (M.aesm_mats H l N).prodMk ih
    have hb := (cont_blkB ((M.Wa l).kf N) ((M.Wb l).kf N) heps).comp_aestronglyMeasurable hp
    have hdb := (cont_blkDB ((M.Wa l).kf N) ((M.Wb l).kf N) heps).comp_aestronglyMeasurable hp
    have hx := continuous_fst.comp_aestronglyMeasurable ih
    have hv := continuous_snd.comp_aestronglyMeasurable ih
    have c1 : Continuous fun q : (Fin (n N) → ℝ) × (Fin (n N) → ℝ) => fun i => q.1 i + M.kres N * q.2 i := by
      fun_prop
    have c2 : Continuous fun q : (Fin (n N) → ℝ) × (Fin 4 → Fin (n N) → ℝ) =>
        fun i => q.1 i + M.kres N * (q.2 0 i + q.2 1 i + (q.2 2 i + q.2 3 i)) := by
      fun_prop
    refine ((c1.comp_aestronglyMeasurable (hx.prodMk hb)).prodMk
      (c2.comp_aestronglyMeasurable (hv.prodMk hdb))).congr (ae_of_all _ fun ω => ?_)
    beta_reduce; rw [M.state_succ N ω l]
    rfl

theorem aesm_xs (H : PNMeas M) (heps : 0 < M.eps) (N : ℝ) (l : ℕ) :
    AEStronglyMeasurable (fun ω => M.xs N ω l) volume :=
  continuous_fst.comp_aestronglyMeasurable (M.aesm_state H heps N l)

theorem aesm_ss (H : PNMeas M) (heps : 0 < M.eps) (N : ℝ) (l : ℕ) :
    AEStronglyMeasurable (fun ω => M.ss N ω l) volume :=
  continuous_snd.comp_aestronglyMeasurable (M.aesm_state H heps N l)

theorem aesm_blk (H : PNMeas M) (heps : 0 < M.eps) (N : ℝ) (l : ℕ) :
    AEStronglyMeasurable (fun ω => (M.mats l N ω, M.xs N ω l, M.ss N ω l)) volume :=
  (M.aesm_mats H l N).prodMk ((M.aesm_xs H heps N l).prodMk (M.aesm_ss H heps N l))

theorem aesm_db (H : PNMeas M) (heps : 0 < M.eps) (N : ℝ) (l : ℕ) :
    AEStronglyMeasurable (fun ω => M.db N ω l) volume :=
  ((cont_blkDB ((M.Wa l).kf N) ((M.Wb l).kf N) heps).comp_aestronglyMeasurable (M.aesm_blk H heps N l)).congr
    (ae_of_all _ fun ω => (M.db_eq N ω l).symm)

theorem aesm_b (H : PNMeas M) (heps : 0 < M.eps) (N : ℝ) (l : ℕ) :
    AEStronglyMeasurable (fun ω => M.b N ω l) volume :=
  ((cont_blkB ((M.Wa l).kf N) ((M.Wb l).kf N) heps).comp_aestronglyMeasurable (M.aesm_blk H heps N l)).congr
    (ae_of_all _ fun ω => (M.b_eq N ω l).symm)

end PNNet

end TensorEngine.Rules.TrainedDeep
