/- HORTH at Gaussian init: flipping a block's last init matrix fixes its incoming stream and the operator-norm event
   and negates its branch. The joint Gaussian law with independent input preserves the flip and supplies the block
   and matrix marginals, so the natural alpha = 1/2 theorem derives HORTH as well as HDEPTH. -/
import TensorEngine.OpsReal.ConvexRead
import TensorEngine.Proofs.TrainedDeep.InitHolderGauss
import TensorEngine.Proofs.TrainedDeep.Sym

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp Trained.Witness

abbrev InitIdx (d w h o L : ℕ) := (Fin o × Fin w) ⊕ ((Fin w × Fin d) ⊕ BlkIdx L w h)
abbrev InitDraw (d w h o L : ℕ) := (InitIdx d w h o L → ℝ) × (Fin d → ℝ)

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ}

/-- The standard Gaussians of all 2L + 2 init matrices as one vector: readout, embedding, blocks. -/
def initZ (Lb : ℝ → ℕ) (Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ)
    (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ) (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ)
    (Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ) (N : ℝ) (ω : Ω N) : InitIdx (d0 N) (n N) (m N) (d3 N) (Lb N) → ℝ
  | .inl q => Zo N q.1 q.2 ω
  | .inr (.inl q) => Ze N q.1 q.2 ω
  | .inr (.inr c) => blocks Za Zb (Lb N) N ω c

/-- The init coordinates and the input. -/
def initV (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ)
    (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ) (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ)
    (Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ) (N : ℝ) (ω : Ω N) : InitDraw (d0 N) (n N) (m N) (d3 N) (Lb N) :=
  (initZ Lb Ze Za Zb Zo N ω, M.X0 N ω)

/-- The standardised init coordinates are jointly iid standard Gaussian and independent of the input. -/
def PNJointInitLaw [∀ N, MeasureSpace (Ω N)] (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ)
    (Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ) (Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ)
    (Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ) (Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ) : Prop :=
  ∀ N : ℝ, HasLaw (initV M Lb Ze Za Zb Zo N)
    ((gaussPi (InitIdx (d0 N) (n N) (m N) (d3 N) (Lb N))).prod (volume.map (M.X0 N))) volume

/-- The coordinates of block t's last matrix. -/
def inBSlice {d w h o L : ℕ} (t : Fin L) : InitIdx d w h o L → Prop
  | .inr (.inr (.inr (s, _, _))) => s = t
  | _ => False

open scoped Classical in
/-- Negates the coordinates of block t's last matrix. -/
noncomputable def flipZ {d w h o L : ℕ} (t : Fin L) : (InitIdx d w h o L → ℝ) ≃ᵐ (InitIdx d w h o L → ℝ) :=
  MeasurableEquiv.piCongrRight fun c => if inBSlice t c then MeasurableEquiv.neg ℝ else MeasurableEquiv.refl ℝ

/-- Negates block t's last matrix and fixes every other coordinate and the input. -/
noncomputable def flipV {d w h o L : ℕ} (t : Fin L) : InitDraw d w h o L ≃ᵐ InitDraw d w h o L :=
  (flipZ t).prodCongr (MeasurableEquiv.refl _)

/-! ### the flip on each coordinate block -/

open scoped Classical in
private theorem flipV_apply {d w h o L : ℕ} (t : Fin L) (v : InitDraw d w h o L) (c : InitIdx d w h o L) :
    (flipV t v).1 c = if inBSlice t c then -v.1 c else v.1 c := by
  show (if inBSlice t c then MeasurableEquiv.neg ℝ else MeasurableEquiv.refl ℝ) (v.1 c) = _
  by_cases hc : inBSlice t c
  · rw [ite_eq_left hc, ite_eq_left hc]
    rfl
  · rw [ite_eq_right hc, ite_eq_right hc]
    rfl

private theorem flipV_fix {d w h o L : ℕ} {t : Fin L} (v : InitDraw d w h o L) {c : InitIdx d w h o L}
    (hc : ¬inBSlice t c) : (flipV t v).1 c = v.1 c :=
  (flipV_apply t v c).trans (ite_eq_right hc)

private theorem flipV_blkB {d w h o L : ℕ} (t : Fin L) (v : InitDraw d w h o L) (i : Fin w) (j : Fin h) :
    (flipV t v).1 (.inr (.inr (.inr (t, i, j)))) = -v.1 (.inr (.inr (.inr (t, i, j)))) :=
  (flipV_apply t v _).trans (ite_eq_left rfl)

private theorem flipV_emb {d w h o L : ℕ} (t : Fin L) (v : InitDraw d w h o L) (q : Fin w × Fin d) :
    (flipV t v).1 (.inr (.inl q)) = v.1 (.inr (.inl q)) := flipV_fix v fun hc => hc

private theorem flipV_out {d w h o L : ℕ} (t : Fin L) (v : InitDraw d w h o L) (q : Fin o × Fin w) :
    (flipV t v).1 (.inl q) = v.1 (.inl q) := flipV_fix v fun hc => hc

private theorem flipV_blkA {d w h o L : ℕ} (t : Fin L) (v : InitDraw d w h o L) (q : Fin L × Fin h × Fin w) :
    (flipV t v).1 (.inr (.inr (.inl q))) = v.1 (.inr (.inr (.inl q))) := flipV_fix v fun hc => hc

private theorem flipV_blkB_ne {d w h o L : ℕ} {s t : Fin L} (hs : s ≠ t) (v : InitDraw d w h o L) (i : Fin w)
    (j : Fin h) : (flipV t v).1 (.inr (.inr (.inr (s, i, j)))) = v.1 (.inr (.inr (.inr (s, i, j)))) :=
  flipV_fix v hs

/-- `Trained.GaussEv`'s operator-norm test on one matrix. -/
def opGood {p q : ℕ} (Z : Fin p → Fin q → ℝ) : Prop :=
  ∀ u : Fin q → ℝ, ∑ i, (∑ j, Z i j * u j) ^ 2 ≤ 64 * ((q : ℝ) + p) * ∑ j, u j ^ 2

/-- `PNEvent` on the coordinates. -/
def coordEvent (d w h o L : ℕ) : Set (InitDraw d w h o L) :=
  {v | opGood (fun i j => v.1 (.inr (.inl (i, j)))) ∧
    (∀ t : Fin L, opGood (fun i j => v.1 (.inr (.inr (eA t (i, j))))) ∧
      opGood (fun i j => v.1 (.inr (.inr (eB t (i, j)))))) ∧ opGood (fun i j => v.1 (.inl (i, j)))}

/-- The stream entering block k, computed from the coordinates. -/
noncomputable def coordX (M : PNNet Ω d0 n m d3) (N : ℝ) (L k : ℕ) (v : InitDraw (d0 N) (n N) (m N) (d3 N) L) :
    Fin (n N) → ℝ :=
  Sewing.flow (M.Fcan N L (fun c => v.1 (.inr (.inr c)))) 0 k
    (Ops.linear (M.We.kf N) (fun i j => M.We.sd N * v.1 (.inr (.inl (i, j)))) v.2)

/-- Block t's branch, computed from the coordinates. -/
noncomputable def coordB (M : PNNet Ω d0 n m d3) (N : ℝ) (L : ℕ) (t : Fin L)
    (v : InitDraw (d0 N) (n N) (m N) (d3 N) L) : Fin (n N) → ℝ :=
  M.cU N (fun c => v.1 (.inr (.inr c))) t (coordX M N L t v)

variable {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
variable {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
variable {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}

/-- The stream, the branches and the event read only the init coordinates and the input. -/
theorem init_forward_factors (hg : PNIsGauss M Lb Ze Za Zb Zo) (N : ℝ) (ω : Ω N) :
    let v := initV M Lb Ze Za Zb Zo N ω
    (∀ k ≤ Lb N, M.xs N ω k = coordX M N (Lb N) k v) ∧
    (∀ t : Fin (Lb N), M.b N ω t = coordB M N (Lb N) t v) ∧
    (ω ∈ PNEvent Lb Ze Za Zb Zo N ↔ v ∈ coordEvent (d0 N) (n N) (m N) (d3 N) (Lb N)) := by
  let v := initV M Lb Ze Za Zb Zo N ω
  have hx (k : ℕ) (hk : k ≤ Lb N) : M.xs N ω k = coordX M N (Lb N) k v := by
    induction k with
    | zero =>
      have he : M.We.W0' N ω = fun i j => M.We.sd N * Ze N i j ω := funext fun i => funext fun j => hg.1 N i j ω
      change Ops.linear (M.We.kf N) (M.We.W0' N ω) (M.X0 N ω) = _
      rw [he]
      rfl
    | succ k ih =>
      have hk' : k < Lb N := Nat.lt_of_succ_le hk
      calc
        M.xs N ω (k + 1) = M.Fi N ω k (M.xs N ω k) := M.xs_succ N ω k
        _ = M.Fpad (Lb N) N ω k (M.xs N ω k) := by simp only [PNNet.Fpad, ite_eq_left hk']
        _ = M.Fcan N (Lb N) (blocks Za Zb (Lb N) N ω) k (coordX M N (Lb N) k v) := by
          rw [Fpad_eq_Fcan hg N ω, ih hk'.le]
        _ = coordX M N (Lb N) (k + 1) v := by simp only [coordX, Sewing.flow, Nat.zero_add, v, initV, initZ]
  refine ⟨hx, ?_, ?_⟩
  · intro t
    have ha : (M.Wa t).W0' N ω = M.cA N (blocks Za Zb (Lb N) N ω) t :=
      funext fun i => funext fun j => hg.2.1 N t t.isLt i j ω
    have hb : (M.Wb t).W0' N ω = M.cB N (blocks Za Zb (Lb N) N ω) t :=
      funext fun i => funext fun j => hg.2.2.1 N t t.isLt i j ω
    simp only [PNNet.b, PNNet.bb, PNNet.bh, PNNet.ba, PNNet.bu, PNNet.linAt, coordB, PNNet.cU, PNNet.cH,
      hx t t.isLt.le, ha, hb, v, initV, initZ]
  · simp only [PNEvent, Set.mem_inter_iff, Set.mem_iInter, Finset.mem_range]
    constructor
    · rintro ⟨⟨he, hbl⟩, ho⟩
      exact ⟨he, fun t => hbl t t.isLt, ho⟩
    · rintro ⟨he, hbl, ho⟩
      exact ⟨⟨he, fun l hl => hbl ⟨l, hl⟩⟩, ho⟩

/-- A linear layer of measurable matrix and input is measurable. -/
private theorem measurable_initLinear {α : Type*} [MeasurableSpace α] {p q : ℕ} (k : ℝ)
    {W : α → Fin p → Fin q → ℝ} {x : α → Fin q → ℝ} (hW : Measurable W) (hx : Measurable x) :
    Measurable fun v => Ops.linear k (W v) (x v) :=
  have hc : Continuous fun a : (Fin p → Fin q → ℝ) × (Fin q → ℝ) => Ops.linear k a.1 a.2 :=
    cont_linear k continuous_fst continuous_snd
  hc.measurable.comp (hW.prodMk hx)

/-- A matrix read from the coordinates is measurable. -/
private theorem measurable_coordMat {d w h o L p q : ℕ} (sd : ℝ) (e : Fin p × Fin q → InitIdx d w h o L) :
    Measurable fun (v : InitDraw d w h o L) i j => sd * v.1 (e (i, j)) :=
  measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j =>
    ((measurable_pi_apply (e (i, j))).comp measurable_fst : Measurable fun v : InitDraw d w h o L => v.1 (e (i, j))).const_mul sd

/-- A block's branch on the coordinates is measurable in the coordinates and its input. -/
private theorem measurable_coordU (M : PNNet Ω d0 n m d3) (N : ℝ) {L : ℕ} (s : Fin L)
    {x : InitDraw (d0 N) (n N) (m N) (d3 N) L → Fin (n N) → ℝ} (hx : Measurable x) :
    Measurable fun v => M.cU N (fun c => v.1 (.inr (.inr c))) s (x v) := by
  let I := InitIdx (d0 N) (n N) (m N) (d3 N) L
  have ha := measurable_coordMat ((M.Wa s).sd N) fun q => (.inr (.inr (eA s q)) : I)
  have hb := measurable_coordMat ((M.Wb s).sd N) fun q => (.inr (.inr (eB s q)) : I)
  have hn : Measurable fun v => Ops.rmsnorm M.eps (x v) :=
    measurable_pi_iff.2 (Ops.measurable_rmsnorm M.eps fun i => (measurable_pi_apply i).comp hx)
  exact measurable_initLinear ((M.Wb s).kf N) hb
    (cont_reluV.measurable.comp (measurable_initLinear ((M.Wa s).kf N) ha hn))

/-- The stream on the coordinates is measurable. -/
theorem measurable_coordX (M : PNNet Ω d0 n m d3) (N : ℝ) (L k : ℕ) : Measurable (coordX M N L k) := by
  induction k with
  | zero =>
    exact measurable_initLinear (M.We.kf N)
      (measurable_coordMat (M.We.sd N) fun q => (.inr (.inl q) : InitIdx (d0 N) (n N) (m N) (d3 N) L)) measurable_snd
  | succ k ih =>
    change Measurable fun v => M.Fcan N L (fun c => v.1 (.inr (.inr c))) (0 + k) (coordX M N L k v)
    rw [Nat.zero_add]
    by_cases hk : k < L
    · simp only [M.Fcan_of_lt hk]
      exact measurable_pi_iff.2 fun i => ((measurable_pi_apply i).comp ih).add
        (((measurable_pi_apply i).comp (measurable_coordU M N ⟨k, hk⟩ ih)).const_mul _)
    · simpa only [M.Fcan_of_ge hk] using ih

/-- The truncated cross term on the coordinates is measurable (for any norm ε). -/
private theorem measurable_coordCross (M : PNNet Ω d0 n m d3) (N : ℝ) {L : ℕ} (t : Fin L) :
    Measurable ((coordEvent (d0 N) (n N) (m N) (d3 N) L).indicator
      (fun v => crossN (coordX M N L t v) (coordB M N L t v))) := by
  have hcoord (c : InitIdx (d0 N) (n N) (m N) (d3 N) L) :
      Continuous fun v : InitDraw (d0 N) (n N) (m N) (d3 N) L => v.1 c := (continuous_apply c).comp continuous_fst
  have hclosed {p q : ℕ} (e : Fin p × Fin q → InitIdx (d0 N) (n N) (m N) (d3 N) L) :
      IsClosed {v : InitDraw (d0 N) (n N) (m N) (d3 N) L | opGood (fun i j => v.1 (e (i, j)))} := by
    simp only [opGood, Set.ofPred_forall]
    exact isClosed_iInter fun u => isClosed_le
      (continuous_finsetSum _ fun i _ =>
        (continuous_finsetSum _ fun j _ => (hcoord (e (i, j))).mul continuous_const).pow 2)
      continuous_const
  have hE : IsClosed (coordEvent (d0 N) (n N) (m N) (d3 N) L) := by
    simp only [coordEvent, Set.ofPred_and, Set.ofPred_forall]
    exact (hclosed fun q => .inr (.inl q)).inter ((isClosed_iInter fun s : Fin L =>
      (hclosed fun q => .inr (.inr (eA s q))).inter (hclosed fun q => .inr (.inr (eB s q)))).inter (hclosed Sum.inl))
  have hx := measurable_coordX M N L t
  have hcross : Measurable fun v => crossN (coordX M N L t v) (coordB M N L t v) :=
    (Finset.measurable_sum _ fun i _ => ((measurable_pi_apply i).comp hx).mul
      ((measurable_pi_apply i).comp (measurable_coordU M N t hx))).div_const _
  exact hcross.indicator hE.measurableSet

/-- The flip of block t fixes the stream entering block t (it reads only blocks < t). -/
private theorem coordX_flip (M : PNNet Ω d0 n m d3) (N : ℝ) {L : ℕ} (t : Fin L)
    (v : InitDraw (d0 N) (n N) (m N) (d3 N) L) : coordX M N L t (flipV t v) = coordX M N L t v := by
  have he : (fun i j => M.We.sd N * (flipV t v).1 (.inr (.inl (i, j)))) =
      fun i j => M.We.sd N * v.1 (.inr (.inl (i, j))) := by
    simp only [flipV_emb]
  unfold coordX
  rw [he]
  refine M.flow_reads (N := N) (L := L) 0
    (Ops.linear (M.We.kf N) (fun i j => M.We.sd N * v.1 (.inr (.inl (i, j)))) v.2) t
    (fun c => (flipV t v).1 (.inr (.inr c))) (fun c => v.1 (.inr (.inr c))) fun c hc => ?_
  rcases c with c | ⟨s, i, j⟩
  · exact flipV_blkA t v c
  · have hs : s ≠ t := fun e => by
      simp only [past, Finset.mem_filter, Finset.mem_univ, true_and, rank_inr, e, Nat.zero_add] at hc
      omega
    exact flipV_blkB_ne hs v i j

/-- The flip of block t negates block t's branch. -/
private theorem coordB_flip (M : PNNet Ω d0 n m d3) (N : ℝ) {L : ℕ} (t : Fin L)
    (v : InitDraw (d0 N) (n N) (m N) (d3 N) L) : coordB M N L t (flipV t v) = fun i => -coordB M N L t v i := by
  have hh := M.cH_congr (N := N) t (ω := fun c => (flipV t v).1 (.inr (.inr c)))
    (ω' := fun c => v.1 (.inr (.inr c))) (fun q => flipV_blkA t v _)
    (coordX M N L t v)
  unfold coordB PNNet.cU
  rw [coordX_flip M N t v, hh]
  have hb : M.cB N (fun c => (flipV t v).1 (.inr (.inr c))) t =
      fun i j => -M.cB N (fun c => v.1 (.inr (.inr c))) t i j := by
    funext i j
    simp only [PNNet.cB, flipV_blkB, mul_neg]
  rw [hb]
  exact linear_neg_mat_gen _ _ _

/-- The flip fixes the event (block t's test reads its matrix through squares). -/
private theorem coordEvent_flip {d w h o L : ℕ} (t : Fin L) (v : InitDraw d w h o L) :
    flipV t v ∈ coordEvent d w h o L ↔ v ∈ coordEvent d w h o L := by
  simp only [coordEvent, Set.mem_ofPred_eq, eA, eB, flipV_emb, flipV_out, flipV_blkA]
  refine and_congr Iff.rfl (and_congr (forall_congr' fun s => and_congr Iff.rfl ?_) Iff.rfl)
  by_cases hs : s = t
  · subst hs
    simp only [opGood, flipV_blkB, neg_mul, Finset.sum_neg_distrib, neg_sq]
  · simp only [flipV_blkB_ne hs]

variable [∀ N, MeasureSpace (Ω N)]

/-- **HORTH from a joint init law invariant under each block's last-matrix flip.** -/
theorem horth_of_flipLaw (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hV : ∀ N, AEMeasurable (initV M Lb Ze Za Zb Zo N) volume)
    (hs : ∀ N (t : Fin (Lb N)), MeasurePreserving (flipV t)
      (volume.map (initV M Lb Ze Za Zb Zo N)) (volume.map (initV M Lb Ze Za Zb Zo N))) :
    ∀ N, ∀ l < Lb N, ∫ ω, (PNEvent Lb Ze Za Zb Zo N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0 := by
  intro N l hl
  let t : Fin (Lb N) := ⟨l, hl⟩
  let E := coordEvent (d0 N) (n N) (m N) (d3 N) (Lb N)
  let G := E.indicator fun v => crossN (coordX M N (Lb N) t v) (coordB M N (Lb N) t v)
  calc
    _ = ∫ ω, G (initV M Lb Ze Za Zb Zo N ω) := by
      refine integral_congr_ae (Filter.Eventually.of_forall fun ω => ?_)
      obtain ⟨hx, hb, he⟩ := init_forward_factors hg N ω
      dsimp only [G]
      by_cases hω : ω ∈ PNEvent Lb Ze Za Zb Zo N
      · rw [Set.indicator_of_mem hω, Set.indicator_of_mem (he.1 hω), hx l hl.le, hb t]
      · have hmiss : initV M Lb Ze Za Zb Zo N ω ∉ E := fun h => hω (he.2 h)
        rw [Set.indicator_of_notMem hω, Set.indicator_of_notMem hmiss]
    _ = ∫ v, G v ∂(volume.map (initV M Lb Ze Za Zb Zo N)) :=
      (hasLaw_map (hV N)).integral_comp (measurable_coordCross M N t).aestronglyMeasurable
    _ = 0 := integral_ind_odd E (flipV t) (hs N t) (coordEvent_flip t) _ fun v _ => by
      rw [coordX_flip M N t v, coordB_flip M N t v]
      exact crossN_neg_gen _ _

open scoped Classical in
/-- The flip preserves the Gaussian law times any input law. -/
private theorem measurePreserving_flipV {d w h o L : ℕ} (t : Fin L) (ν : Measure (Fin d → ℝ)) [SFinite ν] :
    MeasurePreserving (flipV t) ((gaussPi (InitIdx d w h o L)).prod ν) ((gaussPi (InitIdx d w h o L)).prod ν) := by
  have hz : MeasurePreserving (flipZ t) (gaussPi (InitIdx d w h o L)) (gaussPi (InitIdx d w h o L)) := by
    refine measurePreserving_pi (fun _ : InitIdx d w h o L => gaussianReal 0 1) (fun _ => gaussianReal 0 1)
      (f := fun c => ⇑(if inBSlice t c then MeasurableEquiv.neg ℝ else MeasurableEquiv.refl ℝ)) fun c => ?_
    by_cases hc : inBSlice t c
    · simp only [ite_eq_left hc]
      refine ⟨(MeasurableEquiv.neg ℝ).measurable, ?_⟩
      change (gaussianReal 0 1).map (fun x : ℝ => -x) = gaussianReal 0 1
      rw [gaussianReal_map_neg, neg_zero]
    · simp only [ite_eq_right hc]
      exact MeasurePreserving.id (gaussianReal 0 1)
  exact hz.prod (MeasurePreserving.id ν)

/-- **HORTH at jointly iid Gaussian init independent of the input.** -/
theorem horth_of_gauss [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
    (hg : PNIsGauss M Lb Ze Za Zb Zo) (hJ : PNJointInitLaw M Lb Ze Za Zb Zo) :
    ∀ N, ∀ l < Lb N, ∫ ω, (PNEvent Lb Ze Za Zb Zo N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0 := by
  refine horth_of_flipLaw hg (fun N => (hJ N).aemeasurable) fun N t => ?_
  rw [(hJ N).map_eq]
  have := (volume : Measure (Ω N)).isFiniteMeasure_map (M.X0 N)
  exact measurePreserving_flipV t (volume.map (M.X0 N))

/-- Coordinates of a `gaussPi` vector along an injection are `gaussPi`. -/
theorem hasLaw_gaussPi_restrict {α ι κ : Type} [MeasurableSpace α] [Fintype ι] [DecidableEq ι] [Fintype κ]
    {μ : Measure α} {Z : α → ι → ℝ} (hZ : HasLaw Z (gaussPi ι) μ) {e : κ → ι} (he : Function.Injective e) :
    HasLaw (fun ω c => Z ω (e c)) (gaussPi κ) μ := by
  have hR : HasLaw (fun z : ι → ℝ => fun c => z (e c)) (gaussPi κ) (gaussPi ι) :=
    ⟨(measurable_pi_iff.2 fun c => measurable_pi_apply (e c)).aemeasurable, gaussPi_map_restrict he⟩
  exact hR.fun_comp hZ

/-- A `gaussPi` vector has independent standard Gaussian entries. -/
private theorem gaussPi_entry_laws {α ι : Type} [MeasurableSpace α] [Fintype ι] [DecidableEq ι]
    {μ : Measure α} [IsProbabilityMeasure μ] {Z : α → ι → ℝ} (hZ : HasLaw Z (gaussPi ι) μ) :
    iIndepFun (fun c ω => Z ω c) μ ∧ ∀ c, HasLaw (fun ω => Z ω c) (gaussianReal 0 1) μ :=
  have hcoord (c : ι) := (hasLaw_coord c).fun_comp hZ
  ⟨(iIndepFun_iff_hasLaw_pi_pi hcoord).2 hZ, hcoord⟩

variable [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))] {A : Finset String} {r : String → ℝ}

/-- The input's law is a probability measure. -/
private theorem isProbabilityMeasure_inputLaw (hJ : PNJointInitLaw M Lb Ze Za Zb Zo) (N : ℝ) :
    IsProbabilityMeasure (volume.map (M.X0 N)) :=
  (Measure.isProbabilityMeasure_map_iff
    (measurable_snd.comp_aemeasurable (hJ N).aemeasurable : AEMeasurable (M.X0 N) volume)).2 inferInstance

/-- The joint law's Gaussian marginal. -/
theorem hasLaw_initZ (hJ : PNJointInitLaw M Lb Ze Za Zb Zo) (N : ℝ) :
    HasLaw (initZ Lb Ze Za Zb Zo N) (gaussPi (InitIdx (d0 N) (n N) (m N) (d3 N) (Lb N))) volume := by
  have := isProbabilityMeasure_inputLaw hJ N
  exact (measurePreserving_fst (μ := gaussPi (InitIdx (d0 N) (n N) (m N) (d3 N) (Lb N)))
    (ν := volume.map (M.X0 N))).fun_comp_hasLaw (hJ N)

/-- The readout's coordinates, and the others with the input. -/
private def splitV {d w h o L : ℕ} (v : InitDraw d w h o L) :
    (Fin o × Fin w → ℝ) × (((Fin w × Fin d) ⊕ BlkIdx L w h → ℝ) × (Fin d → ℝ)) :=
  (fun q => v.1 (.inl q), fun c => v.1 (.inr c), v.2)

private theorem measurePreserving_splitV {d w h o L : ℕ} (ν : Measure (Fin d → ℝ)) [SFinite ν] :
    MeasurePreserving (splitV (d := d) (w := w) (h := h) (o := o) (L := L)) ((gaussPi _).prod ν)
      ((gaussPi _).prod ((gaussPi _).prod ν)) :=
  (measurePreserving_prodAssoc _ _ ν).comp
    ((measurePreserving_sumPiEquivProdPi fun _ => gaussianReal 0 1).prod (MeasurePreserving.id ν))

/-- An init draw from the non-readout coordinates and the input (readout coordinates 0). -/
private def joinV {d w h o L : ℕ} (p : ((Fin w × Fin d) ⊕ BlkIdx L w h → ℝ) × (Fin d → ℝ)) : InitDraw d w h o L :=
  (Sum.elim (fun _ => 0) p.1, p.2)

private theorem measurable_joinV {d w h o L : ℕ} : Measurable (joinV (d := d) (w := w) (h := h) (o := o) (L := L)) := by
  refine (measurable_pi_iff.2 fun c => ?_).prodMk measurable_snd
  rcases c with q | c
  exacts [measurable_const, (measurable_pi_apply c).comp measurable_fst]

open scoped Classical in
/-- **The readout's forward claim at jointly iid Gaussian init independent of the input**: its init row has the
    Gaussian second moments and is independent of the final norm's output at the base point, which reads the other
    coordinates and the input only. -/
theorem pnReadout_of_joint (hg : PNIsGauss M Lb Ze Za Zb Zo) (hJ : PNJointInitLaw M Lb Ze Za Zb Zo) :
    PNReadout M Lb := by
  have hWo (N : ℝ) (i j) : M.Wo.W0 N i j = fun ω => M.Wo.sd N * initZ Lb Ze Za Zb Zo N ω (.inl (i, j)) :=
    funext (hg.2.2.2 N i j)
  have hint (N : ℝ) {g : (InitIdx (d0 N) (n N) (m N) (d3 N) (Lb N) → ℝ) → ℝ} (hgm : Measurable g) :
      ∫ ω, g (initZ Lb Ze Za Zb Zo N ω) = ∫ a, g a ∂gaussPi _ :=
    (hasLaw_initZ hJ N).integral_comp hgm.aestronglyMeasurable
  let F (N : ℝ) (v : InitDraw (d0 N) (n N) (m N) (d3 N) (Lb N)) := Ops.rmsnorm M.eps (coordX M N (Lb N) (Lb N) v)
  have hF (N : ℝ) : Measurable (F N) :=
    measurable_pi_iff.2 (Ops.measurable_rmsnorm M.eps fun i => (measurable_pi_apply i).comp (measurable_coordX M N _ _))
  have hf (N : ℝ) : (fun ω => M.f (Lb N) N ω) = fun ω => F N (initV M Lb Ze Za Zb Zo N ω) :=
    funext fun ω => congrArg (Ops.rmsnorm M.eps) ((init_forward_factors hg N ω).1 (Lb N) le_rfl)
  refine ⟨fun N i j => ?_, fun N i j j' hjj => ?_, fun N i j => ?_, fun N i => ?_, fun N j => ?_⟩
  · rw [hWo]
    exact ((hasLaw_initZ hJ N).memLp_comp (memLp_coord (.inl (i, j)))).const_mul _
  · have hne : (.inl (i, j) : InitIdx (d0 N) (n N) (m N) (d3 N) (Lb N)) ≠ .inl (i, j') := fun h => hjj (by simpa using h)
    rw [hWo, hWo]
    calc
      _ = ∫ a, M.Wo.sd N ^ 2 * (a (.inl (i, j)) * a (.inl (i, j')))
          ∂gaussPi (InitIdx (d0 N) (n N) (m N) (d3 N) (Lb N)) := by
        rw [← hint N (by fun_prop)]
        exact integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)
      _ = 0 := by rw [integral_const_mul, integral_coord_mul hne, mul_zero]
  · rw [hWo]
    calc
      _ = ∫ a, M.Wo.sd N ^ 2 * a (.inl (i, j)) ^ 2 ∂gaussPi (InitIdx (d0 N) (n N) (m N) (d3 N) (Lb N)) := by
        rw [← hint N (by fun_prop)]
        exact integral_congr_ae (Filter.Eventually.of_forall fun ω => by ring)
      _ = M.Wo.sd N ^ 2 := by rw [integral_const_mul, integral_coord_sq, mul_one]
  · have := isProbabilityMeasure_inputLaw hJ N
    have hW := (measurePreserving_splitV (volume.map (M.X0 N))).comp_hasLaw (hJ N)
    have hind := (indepFun_iff_hasLaw_prodMk_prod (measurePreserving_fst.comp_hasLaw hW)
      (measurePreserving_snd.comp_hasLaw hW)).2 hW
    refine (hind.comp (measurable_pi_iff.2 fun j => (measurable_pi_apply (i, j)).const_mul (M.Wo.sd N))
      ((hF N).comp measurable_joinV)).congr ?_ ?_
    · exact Filter.Eventually.of_forall fun ω => funext fun j => (hg.2.2.2 N i j ω).symm
    · exact Filter.Eventually.of_forall fun ω => (congrFun (hf N) ω).symm
  · rw [show (fun ω => M.f (Lb N) N ω j) = fun ω => F N (initV M Lb Ze Za Zb Zo N ω) j from
      funext fun ω => congrFun (congrFun (hf N) ω) j]
    exact ((measurable_pi_apply j).comp (hF N)).comp_aemeasurable (hJ N).aemeasurable |>.aestronglyMeasurable

/-- The base hypotheses from the structure, Adam's steps and the joint Gaussian init law. -/
theorem toBase0_of_gauss {mu kexp : Exp} (S : PNStruct M Lb A r kexp)
    (hadam : PNAdam M A r mu) (hg : PNIsGauss M Lb Ze Za Zb Zo) (hJ : PNJointInitLaw M Lb Ze Za Zb Zo) :
    PNBase0 M Lb A r mu kexp :=
  { S, pnReadout_of_joint hg hJ with adam := hadam }

open scoped Classical in
/-- The natural alpha = 1/2 bound on `PNEvent` derives HORTH, HDEPTH (κ = 0) and the readout's forward claim from
    the structure `PNStruct`, Adam's steps, `PNIsGauss`, the joint Gaussian init law and measurability. -/
theorem prenorm_trained_half_gauss_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ}
    (S : PNStruct M Lb A r (PreNorm.depth (-1/2))) (hadam : PNAdam M A r muHalf)
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo) (hmeas : PNMeas M) (hmZ : ∀ N, Measurable (initZ Lb Ze Za Zb Zo N))
    (hJ : PNJointInitLaw M Lb Ze Za Zb Zo) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧ PNHDepthAdd M Lb (PNEvent Lb Ze Za Zb Zo) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) := by
  have hZ := hasLaw_initZ hJ
  have H := toBase0_of_gauss S hadam hg hJ
  have hlaw (N : ℝ) (_ : 1 ≤ N) : HasLaw (blocks Za Zb (Lb N) N) (gaussPi (BlkIdx (Lb N) (n N) (m N))) volume :=
    hasLaw_gaussPi_restrict (hZ N) (e := fun c => .inr (.inr c)) fun _ _ eq => Sum.inr.inj (Sum.inr.inj eq)
  have he (N : ℝ) := gaussPi_entry_laws (hasLaw_gaussPi_restrict (hZ N)
    (e := fun q : Fin (n N) × Fin (d0 N) => .inr (.inl q)) fun _ _ eq => Sum.inl.inj (Sum.inr.inj eq))
  have ha (N : ℝ) (t : Fin (Lb N)) := gaussPi_entry_laws (hasLaw_gaussPi_restrict (hZ N)
    (e := fun q => .inr (.inr (eA t q))) fun _ _ eq => eA_inj t (Sum.inr.inj (Sum.inr.inj eq)))
  have hb (N : ℝ) (t : Fin (Lb N)) := gaussPi_entry_laws (hasLaw_gaussPi_restrict (hZ N)
    (e := fun q => .inr (.inr (eB t q))) fun _ _ eq => eB_inj t (Sum.inr.inj (Sum.inr.inj eq)))
  have ho (N : ℝ) := gaussPi_entry_laws (hasLaw_gaussPi_restrict (hZ N) (e := Sum.inl) fun _ _ eq => Sum.inl.inj eq)
  have hEm := measurableSet_pnEvent (Ze := Ze) (Za := Za) (Zb := Zb) (Zo := Zo) (Lb := Lb)
    (fun N i j => measurable_pi_iff.1 (hmZ N) (.inr (.inl (i, j))))
    (fun N l hl i j => measurable_pi_iff.1 (hmZ N) (.inr (.inr (eA ⟨l, hl⟩ (i, j)))))
    (fun N l hl i j => measurable_pi_iff.1 (hmZ N) (.inr (.inr (eB ⟨l, hl⟩ (i, j)))))
    (fun N i j => measurable_pi_iff.1 (hmZ N) (.inl (i, j)))
  exact ⟨prenorm_trained_half_gauss hr ⟨H, pnHop_of_gauss hg⟩ hmeas (horth_of_gauss hg hJ) hEm hg hlaw,
    hdepth_of_initHolder hr ⟨H, pnHop_of_gauss hg⟩ (pnInitHolder_of_gauss H hg hlaw _),
    measure_pnEvent_compl (fun N => (he N).1) (fun N i j => (he N).2 (i, j))
      (fun N l hl => (ha N ⟨l, hl⟩).1) (fun N l hl i j => (ha N ⟨l, hl⟩).2 (i, j))
      (fun N l hl => (hb N ⟨l, hl⟩).1) (fun N l hl i j => (hb N ⟨l, hl⟩).2 (i, j))
      (fun N => (ho N).1) (fun N i j => (ho N).2 (i, j))⟩

end TensorEngine.Rules.TrainedDeep
