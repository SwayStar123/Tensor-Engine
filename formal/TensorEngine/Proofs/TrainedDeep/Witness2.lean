/- Non-vacuity witness, part 2: measurability of the witness stack's tensors (as genuinely measurable functions of the
   Gaussian coordinates), the coordinates the stream depends on (never the readout's), the trivial training history is
   Adam's (learning rate 0), and the base hypotheses `PNBase0` for both alphas. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Meas
import TensorEngine.Proofs.TrainedDeep.Witness1

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory
open scoped Classical

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp Trained.Witness

/-! ### generic: genuinely measurable states -/

section Generic

set_option synthInstance.maxSize 1024 in
instance bmatsOpens (n m : ℕ) : OpensMeasurableSpace (BMats n m) := by
  unfold BMats
  exact Prod.opensMeasurableSpace

set_option synthInstance.maxSize 1024

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] {d0 n m d3 : ℝ → ℕ}

/-- Every layer's init matrix, step and grown part and the input are measurable (as matrices). -/
def LayMeasM {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) : Prop :=
  ∀ N, Measurable (fun ω => L.W0' N ω) ∧ Measurable (L.G N) ∧ Measurable (L.ΔW N)

structure PNMeasM (M : PNNet Ω d0 n m d3) : Prop where
  hX : ∀ N, Measurable (M.X0 N)
  hE : LayMeasM M.We
  hA : ∀ l, LayMeasM (M.Wa l)
  hB : ∀ l, LayMeasM (M.Wb l)
  hO : LayMeasM M.Wo

theorem LayMeasM.toAE {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} (h : LayMeasM L) : LayMeas L := fun N =>
  ⟨(h N).1.aestronglyMeasurable, (h N).2.1.aestronglyMeasurable, (h N).2.2.aestronglyMeasurable⟩

theorem PNMeasM.toAE {M : PNNet Ω d0 n m d3} (h : PNMeasM M) : PNMeas M :=
  ⟨fun N => (h.hX N).aestronglyMeasurable, h.hE.toAE, fun l => (h.hA l).toAE, fun l => (h.hB l).toAE, h.hO.toAE⟩

namespace PNNet

variable (M : PNNet Ω d0 n m d3)

theorem meas_mats (H : PNMeasM M) (l : ℕ) (N : ℝ) : Measurable (M.mats l N) :=
  (((H.hA l N).1.prodMk ((H.hA l N).2.1.prodMk (H.hA l N).2.2))).prodMk
    ((H.hB l N).1.prodMk ((H.hB l N).2.1.prodMk (H.hB l N).2.2))

theorem meas_state (H : PNMeasM M) (heps : 0 < M.eps) (N : ℝ) : ∀ l, Measurable (fun ω => M.state N ω l)
  | 0 => by
    have he := (cont_linear (M.We.kf N) continuous_fst continuous_snd).measurable.comp
        ((H.hE N).1.prodMk (H.hX N))
    have hd := (cont_linChg (M.We.kf N) (continuous_fst.comp continuous_fst)
        (continuous_fst.comp (continuous_snd.comp continuous_fst))
        (continuous_snd.comp (continuous_snd.comp continuous_fst)) continuous_snd
        (continuous_const (y := fun (_ : Fin 3) (_ : Fin (d0 N)) => (0 : ℝ)))).measurable.comp
        (((H.hE N).1.prodMk ((H.hE N).2.1.prodMk (H.hE N).2.2)).prodMk (H.hX N))
    have hs : Continuous fun D : Fin 3 → Fin (n N) → ℝ => fun i => D 0 i + D 1 i + D 2 i := by fun_prop
    have h := he.prodMk (hs.measurable.comp hd)
    convert h using 1
    funext ω
    rw [M.state_zero N ω]
    rfl
  | l + 1 => by
    have ih := meas_state H heps N l
    have hp : Measurable (fun ω => (M.mats l N ω, M.state N ω l)) := (M.meas_mats H l N).prodMk ih
    have hb := (cont_blkB ((M.Wa l).kf N) ((M.Wb l).kf N) heps).measurable.comp hp
    have hdb := (cont_blkDB ((M.Wa l).kf N) ((M.Wb l).kf N) heps).measurable.comp hp
    have hx := continuous_fst.measurable.comp ih
    have hv := continuous_snd.measurable.comp ih
    have c1 : Continuous fun q : (Fin (n N) → ℝ) × (Fin (n N) → ℝ) => fun i => q.1 i + M.kres N * q.2 i := by
      fun_prop
    have c2 : Continuous fun q : (Fin (n N) → ℝ) × (Fin 3 → Fin (n N) → ℝ) =>
        fun i => q.1 i + M.kres N * (q.2 0 i + q.2 1 i + q.2 2 i) := by
      fun_prop
    have h := (c1.measurable.comp (hx.prodMk hb)).prodMk (c2.measurable.comp (hv.prodMk hdb))
    convert h using 1
    funext ω
    rw [M.state_succ N ω l]
    rfl

theorem meas_xs (H : PNMeasM M) (heps : 0 < M.eps) (N : ℝ) (l : ℕ) : Measurable (fun ω => M.xs N ω l) :=
  continuous_fst.measurable.comp (M.meas_state H heps N l)

theorem meas_f (H : PNMeasM M) (heps : 0 < M.eps) (L : ℕ) (N : ℝ) : Measurable (fun ω => M.f L N ω) :=
  (cont_rmsnorm heps).measurable.comp (M.meas_xs H heps N L)

/-- The stream depends on the draw only through the layers it reads (not the readout). -/
theorem state_congr (N : ℝ) (a a' : Ω N) (L : ℕ)
    (h0 : M.emb N a = M.emb N a' ∧ M.demb N a = M.demb N a') (hm : ∀ l < L, M.mats l N a = M.mats l N a') :
    ∀ l ≤ L, M.state N a l = M.state N a' l := by
  intro l
  induction l with
  | zero =>
    intro _
    rw [M.state_zero N a, M.state_zero N a', h0.1, h0.2]
  | succ l ih =>
    intro hl
    rw [M.state_succ N a l, M.state_succ N a' l, hm l (by omega), ih (by omega)]

end PNNet

end Generic

end TensorEngine.Rules.TrainedDeep

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-! ### the trivial history is Adam's -/

theorem adamStep_zero {m' nn : ℝ → ℕ} (L : LinLayer Om m' nn) (hG : ∀ N ω i j, L.G N ω i j = 0)
    (hΔ : ∀ N ω i j, L.ΔW N ω i j = 0) (b1 b2 ε : ℝ) (t : ℕ) : AdamStep L b1 b2 ε t (fun _ _ => 0) :=
  ⟨fun _ _ _ _ _ => 0, fun N ω i j => by simp [hΔ], fun N ω i j => by simp [hG]⟩

theorem wnet_adam_zero (κ : ℝ → ℝ) (mu : Exp) : PNAdam (wnet κ Hist.zero) A r mu := by
  have up : ∀ e : Exp, Upper A r (fun N => (fun _ : ℝ => (0 : ℝ)) N ^ 2) e := fun e => ⟨0, fun N _ => by simp⟩
  exact ⟨0, 1 / 2, 0, 1, fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ _ => 0, fun _ => 0, fun _ => 0,
    fun _ => 0, fun _ => 0, le_rfl, by norm_num, by norm_num, le_rfl, le_rfl, fun s _ _ N => by simp,
    adamStep_zero (layE Hist.zero) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _ _ _,
    fun l => adamStep_zero (layA Hist.zero l) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _ _ _,
    fun l => adamStep_zero (layB Hist.zero l) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _ _ _,
    adamStep_zero (layO Hist.zero) (fun _ _ _ _ => rfl) (fun _ _ _ _ => rfl) _ _ _ _, up _, up _, up _, up _⟩

/-! ### measurability of the witness -/

theorem measM_layer {m' nn : ℝ → ℕ} (L : LinLayer Om m' nn) (hW : ∀ N i j, Measurable (L.W0 N i j))
    (hG : ∀ N, ∃ c : ℝ, ∀ ω i j, L.G N ω i j = c) (hΔ : ∀ N, ∃ c : ℝ, ∀ ω i j, L.ΔW N ω i j = c) :
    LayMeasM L := fun N => by
  refine ⟨measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => hW N i j, ?_, ?_⟩
  · obtain ⟨c, hc⟩ := hG N
    have : L.G N = fun _ _ _ => c := funext fun ω => funext fun i => funext fun j => hc ω i j
    rw [this]; exact measurable_const
  · obtain ⟨c, hc⟩ := hΔ N
    have : L.ΔW N = fun _ _ _ => c := funext fun ω => funext fun i => funext fun j => hc ω i j
    rw [this]; exact measurable_const

theorem wnet_measM (κ : ℝ → ℝ) (hs : Hist) : PNMeasM (wnet κ hs) :=
  ⟨fun N => measurable_const,
    measM_layer (layE hs) (fun N i j => measurable_const.mul (measurable_Ze N i j)) (fun N => ⟨_, fun _ _ _ => rfl⟩)
      (fun N => ⟨_, fun _ _ _ => rfl⟩),
    fun l => measM_layer (layA hs l) (fun N i j => measurable_const.mul (measurable_Za l N i j)) (fun N => ⟨_, fun _ _ _ => rfl⟩)
      (fun N => ⟨_, fun _ _ _ => rfl⟩),
    fun l => measM_layer (layB hs l) (fun N i j => measurable_const.mul (measurable_Zb l N i j)) (fun N => ⟨_, fun _ _ _ => rfl⟩)
      (fun N => ⟨_, fun _ _ _ => rfl⟩),
    measM_layer (layO hs) (fun N i j => measurable_const.mul (measurable_Zo N i j)) (fun N => ⟨_, fun _ _ _ => rfl⟩)
      (fun N => ⟨_, fun _ _ _ => rfl⟩)⟩

/-! ### the readout's row is independent of the final norm's output -/

/-- The coordinates not belonging to the readout. -/
noncomputable def Tco (N : ℝ) : Finset (Idx N) := by
  classical
  exact Finset.univ.filter fun s => ¬ ∃ x, s = Sum.inr (Sum.inr (Sum.inr x))

theorem mem_Tco {N : ℝ} {s : Idx N} : s ∈ Tco N ↔ ¬ ∃ x, s = Sum.inr (Sum.inr (Sum.inr x)) := by
  classical
  simp [Tco]

noncomputable def So (N : ℝ) (i : Fin (d3 N)) : Finset (Idx N) :=
  Finset.univ.image fun j : Fin (n N) => (Sum.inr (Sum.inr (Sum.inr (i, j))) : Idx N)

theorem disjoint_So_Tco (N : ℝ) (i : Fin (d3 N)) : Disjoint (So N i) (Tco N) := by
  rw [Finset.disjoint_left]
  intro x hx hx'
  simp only [So, Finset.mem_image, Finset.mem_univ, true_and] at hx
  obtain ⟨j, rfl⟩ := hx
  exact mem_Tco.1 hx' ⟨(i, j), rfl⟩

theorem wnet_state_dep (κ : ℝ → ℝ) (hs : Hist) (N : ℝ) (a a' : Om N) (h : ∀ s ∈ Tco N, a s = a' s) (l : ℕ) :
    (wnet κ hs).state N a l = (wnet κ hs).state N a' l := by
  have hE : ∀ i j, Ze N i j a = Ze N i j a' := fun i j => h _ (mem_Tco.2 fun ⟨x, hx⟩ => by cases hx)
  have hA : ∀ l i j, Za l N i j a = Za l N i j a' := fun l i j => by
    unfold Za
    split_ifs with hl
    · exact h _ (mem_Tco.2 fun ⟨x, hx⟩ => by cases hx)
    · rfl
  have hB : ∀ l i j, Zb l N i j a = Zb l N i j a' := fun l i j => by
    unfold Zb
    split_ifs with hl
    · exact h _ (mem_Tco.2 fun ⟨x, hx⟩ => by cases hx)
    · rfl
  refine (wnet κ hs).state_congr N a a' l ?_ (fun l' _ => ?_) l le_rfl
  · have e : (wnet κ hs).We.W0' N a = (wnet κ hs).We.W0' N a' := by
      funext i j; show 1 * Ze N i j a = 1 * Ze N i j a'; rw [hE]
    refine ⟨?_, ?_⟩
    · simp only [PNNet.emb, PNNet.linAt, e]; rfl
    · simp only [PNNet.demb, PNNet.chgAt, e]; rfl
  · have eA : ((wnet κ hs).Wa l').W0' N a = ((wnet κ hs).Wa l').W0' N a' := by
      funext i j; show N ^ (-(1 / 2 : ℝ)) * Za l' N i j a = N ^ (-(1 / 2 : ℝ)) * Za l' N i j a'; rw [hA]
    have eB : ((wnet κ hs).Wb l').W0' N a = ((wnet κ hs).Wb l').W0' N a' := by
      funext i j; show N ^ (-(1 / 2 : ℝ)) * Zb l' N i j a = N ^ (-(1 / 2 : ℝ)) * Zb l' N i j a'; rw [hB]
    simp only [PNNet.mats, eA, eB]
    rfl

theorem wnet_hindO (κ : ℝ → ℝ) (hs : Hist) (N : ℝ) (i : Fin (d3 N)) :
    IndepFun (fun ω j => (wnet κ hs).Wo.W0 N i j ω) (fun ω j => (wnet κ hs).f (Lb N) N ω j)
      (volume : Measure (Om N)) := by
  refine indep_of_depends_on (ι := Idx N) (So N i) (Tco N) (disjoint_So_Tco N i) _ _ ?_ ?_ ?_ ?_
  · refine measurable_pi_iff.2 fun j => ?_
    exact measurable_const.mul (measurable_pi_apply _)
  · exact (wnet κ hs).meas_f (wnet_measM κ hs) one_pos (Lb N) N
  · intro a a' h
    funext j
    show N ^ (-1 : ℝ) * a (Sum.inr (Sum.inr (Sum.inr (i, j)))) = N ^ (-1 : ℝ) * a' (Sum.inr (Sum.inr (Sum.inr (i, j))))
    rw [h _ (by simp [So])]
  · intro a a' h
    have hst := wnet_state_dep κ hs N a a' h (Lb N)
    funext j
    show Ops.rmsnorm 1 ((wnet κ hs).xs N a (Lb N)) j = Ops.rmsnorm 1 ((wnet κ hs).xs N a' (Lb N)) j
    have : (wnet κ hs).xs N a (Lb N) = (wnet κ hs).xs N a' (Lb N) := congrArg Prod.fst hst
    rw [this]

end TensorEngine.Rules.TrainedDeep.Witness
