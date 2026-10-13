/- Non-vacuity witness, part 4: the base point's forward orthogonality of each block's branch to the stream it is added
   to, from the sign symmetry of the block's last Gaussian matrix: negating the coordinates of block l's second matrix
   is a measure-preserving flip of the product Gaussian space that fixes the operator-norm event (its tail condition
   depends on the matrix through sums of squares), fixes the stream x_l (which reads only the blocks before l), and
   negates the branch b_l = k_B B_l (...) (B_l enters linearly). Then the alpha = 1/2 witness. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.Witness3

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 4000000

open MeasureTheory ProbabilityTheory Finset
open scoped Classical

namespace TensorEngine.Rules.TrainedDeep.Witness

open TensorEngine.Rules Exp Trained.Witness

/-- The coordinates of block l's second matrix. -/
def IsBl (l : ℕ) (N : ℝ) (s : Idx N) : Prop :=
  ∃ (h : l < Lb N) (i : Fin (n N)) (j : Fin (m N)), s = Sum.inr (Sum.inr (Sum.inl (⟨l, h⟩, i, j)))

noncomputable def esel (l : ℕ) (N : ℝ) (s : Idx N) : ℝ ≃ᵐ ℝ :=
  if IsBl l N s then MeasurableEquiv.neg ℝ else MeasurableEquiv.refl ℝ

/-- The flip: negate the Gaussians of block l's second matrix. -/
noncomputable def flipE (l : ℕ) (N : ℝ) : Om N ≃ᵐ Om N := MeasurableEquiv.piCongrRight (esel l N)

theorem flip_apply_of_bl {l : ℕ} {N : ℝ} (a : Om N) {s : Idx N} (hs : IsBl l N s) : flipE l N a s = -a s := by
  show (esel l N s) (a s) = -a s
  unfold esel
  rw [if_pos hs]
  rfl

theorem flip_apply_of_not {l : ℕ} {N : ℝ} (a : Om N) {s : Idx N} (hs : ¬ IsBl l N s) : flipE l N a s = a s := by
  show (esel l N s) (a s) = a s
  unfold esel
  rw [if_neg hs]
  rfl

theorem esel_mp (l : ℕ) (N : ℝ) (s : Idx N) :
    MeasurePreserving (esel l N s) (gaussianReal 0 1) (gaussianReal 0 1) := by
  by_cases hs : IsBl l N s
  · unfold esel
    rw [if_pos hs]
    refine ⟨(MeasurableEquiv.neg ℝ).measurable, ?_⟩
    show Measure.map (fun x : ℝ => -x) (gaussianReal 0 1) = gaussianReal 0 1
    rw [gaussianReal_map_neg]; simp
  · unfold esel
    rw [if_neg hs]
    exact MeasurePreserving.id _

theorem flipE_mp (l : ℕ) (N : ℝ) : MeasurePreserving (flipE l N) (volume : Measure (Om N)) volume :=
  measurePreserving_pi (fun _ : Idx N => gaussianReal 0 1) (fun _ => gaussianReal 0 1)
    (f := fun s => (esel l N s : ℝ → ℝ)) (esel_mp l N)

/-! ### what the flip changes -/

theorem not_bl_inl {l : ℕ} {N : ℝ} (x : Fin (n N) × Fin (d0 N)) : ¬ IsBl l N (Sum.inl x) := fun ⟨_, _, _, e⟩ => by
  cases e

theorem not_bl_za {l : ℕ} {N : ℝ} (x : Fin (Lb N) × Fin (m N) × Fin (n N)) : ¬ IsBl l N (Sum.inr (Sum.inl x)) :=
  fun ⟨_, _, _, e⟩ => by cases e

theorem not_bl_zo {l : ℕ} {N : ℝ} (x : Fin (d3 N) × Fin (n N)) : ¬ IsBl l N (Sum.inr (Sum.inr (Sum.inr x))) :=
  fun ⟨_, _, _, e⟩ => by cases e

theorem Ze_flip (l : ℕ) (N : ℝ) (a : Om N) (i j) : Ze N i j (flipE l N a) = Ze N i j a :=
  flip_apply_of_not a (not_bl_inl _)

theorem Zo_flip (l : ℕ) (N : ℝ) (a : Om N) (i j) : Zo N i j (flipE l N a) = Zo N i j a :=
  flip_apply_of_not a (not_bl_zo _)

theorem Za_flip (l l' : ℕ) (N : ℝ) (a : Om N) (i j) : Za l' N i j (flipE l N a) = Za l' N i j a := by
  unfold Za
  split_ifs with h
  · exact flip_apply_of_not a (not_bl_za _)
  · rfl

theorem Zb_flip_same {l : ℕ} {N : ℝ} (h : l < Lb N) (a : Om N) (i j) :
    Zb l N i j (flipE l N a) = -Zb l N i j a := by
  rw [Zb_eq h]
  exact flip_apply_of_bl a ⟨h, i, j, rfl⟩

theorem Zb_flip_other {l l' : ℕ} {N : ℝ} (hne : l' ≠ l) (a : Om N) (i j) :
    Zb l' N i j (flipE l N a) = Zb l' N i j a := by
  unfold Zb
  split_ifs with h'
  · refine flip_apply_of_not a fun ⟨h, i', j', e⟩ => hne ?_
    have := Sum.inl.inj (Sum.inr.inj (Sum.inr.inj e))
    exact congrArg Fin.val (Prod.ext_iff.1 this).1
  · rfl

theorem mem_gaussEv_of_neg {m' nn : ℝ → ℕ} {Z : ∀ N, Fin (m' N) → Fin (nn N) → Om N → ℝ} {N : ℝ} {a b : Om N}
    (h : ∀ i j, Z N i j b = -Z N i j a) : b ∈ Trained.GaussEv Z N ↔ a ∈ Trained.GaussEv Z N := by
  have e : ∀ u : Fin (nn N) → ℝ, ∑ i, (∑ j, Z N i j b * u j) ^ 2 = ∑ i, (∑ j, Z N i j a * u j) ^ 2 := fun u => by
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [h, neg_mul, Finset.sum_neg_distrib, neg_sq]
  simp only [Trained.GaussEv, Set.mem_setOf_eq]
  exact forall_congr' fun u => by rw [e u]

theorem mem_gaussEv_of_eq {m' nn : ℝ → ℕ} {Z : ∀ N, Fin (m' N) → Fin (nn N) → Om N → ℝ} {N : ℝ} {a b : Om N}
    (h : ∀ i j, Z N i j b = Z N i j a) : b ∈ Trained.GaussEv Z N ↔ a ∈ Trained.GaussEv Z N := by
  simp only [Trained.GaussEv, Set.mem_setOf_eq, h]

theorem mem_event_flip {l : ℕ} {N : ℝ} (h : l < Lb N) (a : Om N) :
    flipE l N a ∈ PNEvent Lb Ze Za Zb Zo N ↔ a ∈ PNEvent Lb Ze Za Zb Zo N := by
  rw [mem_pnEvent, mem_pnEvent]
  have e1 := mem_gaussEv_of_eq (Z := Ze) (a := a) (b := flipE l N a) (fun i j => Ze_flip l N a i j)
  have eo := mem_gaussEv_of_eq (Z := Zo) (a := a) (b := flipE l N a) (fun i j => Zo_flip l N a i j)
  have ea : ∀ l' < Lb N, flipE l N a ∈ Trained.GaussEv (Za l') N ↔ a ∈ Trained.GaussEv (Za l') N := fun l' _ =>
    mem_gaussEv_of_eq (Z := Za l') (a := a) (b := flipE l N a) (fun i j => Za_flip l l' N a i j)
  have eb : ∀ l' < Lb N, flipE l N a ∈ Trained.GaussEv (Zb l') N ↔ a ∈ Trained.GaussEv (Zb l') N := fun l' _ => by
    by_cases hll : l' = l
    · subst hll
      exact mem_gaussEv_of_neg (Z := Zb l') (a := a) (b := flipE l' N a) (fun i j => Zb_flip_same h a i j)
    · exact mem_gaussEv_of_eq (Z := Zb l') (a := a) (b := flipE l N a) (fun i j => Zb_flip_other hll a i j)
  constructor
  · rintro ⟨x, hb, y⟩
    exact ⟨e1.1 x, fun l' hl' => ⟨(ea l' hl').1 (hb l' hl').1, (eb l' hl').1 (hb l' hl').2⟩, eo.1 y⟩
  · rintro ⟨x, hb, y⟩
    exact ⟨e1.2 x, fun l' hl' => ⟨(ea l' hl').2 (hb l' hl').1, (eb l' hl').2 (hb l' hl').2⟩, eo.2 y⟩

/-! ### the stream is fixed, the branch negated -/

theorem flip_W0_E (κ : ℝ → ℝ) (hs : Hist) (l : ℕ) (N : ℝ) (a : Om N) :
    (wnet κ hs).We.W0' N (flipE l N a) = (wnet κ hs).We.W0' N a := by
  funext i j; show 1 * Ze N i j (flipE l N a) = 1 * Ze N i j a; rw [Ze_flip]

theorem flip_W0_A (κ : ℝ → ℝ) (hs : Hist) (l l' : ℕ) (N : ℝ) (a : Om N) :
    ((wnet κ hs).Wa l').W0' N (flipE l N a) = ((wnet κ hs).Wa l').W0' N a := by
  funext i j
  show N ^ (-(1 / 2 : ℝ)) * Za l' N i j (flipE l N a) = N ^ (-(1 / 2 : ℝ)) * Za l' N i j a
  rw [Za_flip]

theorem flip_W0_B_other (κ : ℝ → ℝ) (hs : Hist) {l l' : ℕ} (hne : l' ≠ l) (N : ℝ) (a : Om N) :
    ((wnet κ hs).Wb l').W0' N (flipE l N a) = ((wnet κ hs).Wb l').W0' N a := by
  funext i j
  show N ^ (-(1 / 2 : ℝ)) * Zb l' N i j (flipE l N a) = N ^ (-(1 / 2 : ℝ)) * Zb l' N i j a
  rw [Zb_flip_other hne]

theorem flip_W0_B_same (κ : ℝ → ℝ) (hs : Hist) {l : ℕ} {N : ℝ} (h : l < Lb N) (a : Om N) :
    ((wnet κ hs).Wb l).W0' N (flipE l N a) = fun i j => -((wnet κ hs).Wb l).W0' N a i j := by
  funext i j
  show N ^ (-(1 / 2 : ℝ)) * Zb l N i j (flipE l N a) = -(N ^ (-(1 / 2 : ℝ)) * Zb l N i j a)
  rw [Zb_flip_same h]; ring

theorem flip_state (κ : ℝ → ℝ) (hs : Hist) (l : ℕ) (N : ℝ) (a : Om N) :
    ∀ k ≤ l, (wnet κ hs).state N (flipE l N a) k = (wnet κ hs).state N a k := by
  refine (wnet κ hs).state_congr N (flipE l N a) a l ?_ (fun l' hl' => ?_)
  · refine ⟨?_, ?_⟩
    · simp only [PNNet.emb, PNNet.linAt, flip_W0_E]; rfl
    · simp only [PNNet.demb, PNNet.chgAt, flip_W0_E]; rfl
  · simp only [PNNet.mats, flip_W0_A, flip_W0_B_other κ hs (show l' ≠ l by omega)]
    rfl

theorem linear_neg_mat {m' nn : ℕ} (k : ℝ) (W : Fin m' → Fin nn → ℝ) (v : Fin nn → ℝ) :
    Ops.linear k (fun i j => -W i j) v = fun i => -Ops.linear k W v i := by
  funext i
  simp [Ops.linear_apply, Finset.sum_neg_distrib, neg_mul]

theorem flip_b (κ : ℝ → ℝ) (hs : Hist) {l : ℕ} {N : ℝ} (h : l < Lb N) (a : Om N) :
    (wnet κ hs).b N (flipE l N a) l = fun i => -(wnet κ hs).b N a l i := by
  have hx : (wnet κ hs).xs N (flipE l N a) l = (wnet κ hs).xs N a l := congrArg Prod.fst (flip_state κ hs l N a l le_rfl)
  simp only [PNNet.b, PNNet.bb, PNNet.bh, PNNet.ba, PNNet.linAt, hx, flip_W0_A, flip_W0_B_same κ hs h]
  exact linear_neg_mat _ _ _

theorem crossN_neg {n' : ℕ} (u w : Fin n' → ℝ) : crossN u (fun i => -w i) = -crossN u w := by
  simp [crossN, Finset.sum_neg_distrib, neg_div]

theorem wnet_horth (κ : ℝ → ℝ) (hs : Hist) (N : ℝ) (l : ℕ) (hl : l < Lb N) :
    ∫ ω, (PNEvent Lb Ze Za Zb Zo N).indicator
      (fun ω => crossN ((wnet κ hs).xs N ω l) ((wnet κ hs).b N ω l)) ω = 0 := by
  set F : Om N → ℝ := (PNEvent Lb Ze Za Zb Zo N).indicator
    (fun ω => crossN ((wnet κ hs).xs N ω l) ((wnet κ hs).b N ω l)) with hFdef
  have hF : ∀ ω, F (flipE l N ω) = -F ω := fun ω => by
    by_cases hω : ω ∈ PNEvent Lb Ze Za Zb Zo N
    · have hf : flipE l N ω ∈ PNEvent Lb Ze Za Zb Zo N := (mem_event_flip hl ω).2 hω
      simp only [hFdef, Set.indicator_of_mem hω, Set.indicator_of_mem hf]
      have hx : (wnet κ hs).xs N (flipE l N ω) l = (wnet κ hs).xs N ω l :=
        congrArg Prod.fst (flip_state κ hs l N ω l le_rfl)
      rw [hx, flip_b κ hs hl, crossN_neg]
    · have hf : flipE l N ω ∉ PNEvent Lb Ze Za Zb Zo N := fun hh => hω ((mem_event_flip hl ω).1 hh)
      simp only [hFdef, Set.indicator_of_notMem hω, Set.indicator_of_notMem hf, neg_zero]
  have h := (flipE_mp l N).integral_comp' F
  have h2 : ∫ ω : Om N, F (flipE l N ω) = -∫ ω : Om N, F ω := by
    rw [← integral_neg]
    exact integral_congr_ae (Filter.Eventually.of_forall hF)
  have h3 : ∫ ω : Om N, F ω = -∫ ω : Om N, F ω := h.symm.trans h2
  linarith

/-! ### alpha = 1/2 -/

theorem netH_half0 : PNHalf0 netH Lb (PNEvent Lb Ze Za Zb Zo) :=
  ⟨(wnet_measM _ _).toAE, fun N l hl => wnet_horth _ Hist.zero N l hl, wnet_hdepth _⟩

/-- **`prenorm_trained_half_natural` has instances**: its conclusion for the alpha = 1/2 witness. -/
theorem witness_half :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (netH.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  prenorm_trained_half_natural r_nonneg netH_base0 (wnet_isGauss _ _) measurable_Ze
    (fun N l hl => measurable_Za l N) (fun N l hl => measurable_Zb l N) measurable_Zo indep_Ze hasLaw_Ze
    (fun N l hl => indep_Za hl) (fun N l hl => hasLaw_Za hl) (fun N l hl => indep_Zb hl) (fun N l hl => hasLaw_Zb hl)
    indep_Zo hasLaw_Zo netH_half0

end TensorEngine.Rules.TrainedDeep.Witness
