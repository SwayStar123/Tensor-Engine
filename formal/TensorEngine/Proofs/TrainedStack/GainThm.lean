/- The trained pre-norm stack with learned RMS-norm gains: the stack theorems of `TrainedDeep` / `CoreC` applied to the network
   with the gains absorbed into the layers that read them (`Gain.lean`). The gain vectors are trained by Adam (bounded
   entries), the matrices by Adam (`PNBase`) or Muon (`PNCore` + `PNMuon`: a MIXED optimizer statement), at alpha = 1 with no
   further hypothesis and at alpha = 1/2 under HORTH and HDEPTH of the absorbed network (`PNHalfG0`) or under the sign
   symmetry (the gain vectors' history invariant under it, like every other grown part and step), which gives them. -/
import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedStack.CoreC
import TensorEngine.Proofs.TrainedStack.Gain

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ} {A : Finset String} {r : String → ℝ}

/-! ### the stack theorems from the layers' gains (Adam or Muon matrices alike) -/

/-- alpha = 1 from the gains `Gs` with uS = 0. -/
theorem prenorm_one_of_gs (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNCore M Lb E A r (PreNorm.depth (-1)))
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (G : Gs M Lb E 0 gE sE tE gA sA tA gB sB tB gO sO tO) :
    ∀ i (hi : i < PreNorm.vals.length), ChangeR A r (M.q E Lb i) PreNorm.vals[i] := by
  have hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ) ^ 2) 0 := by
    have a := ub_of_upper H.kres
    have b := (ub_size H.hL).pow_two (size_nonneg Lb)
    rw [val_depth] at a
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => by positivity)).mono (by push_cast; linarith)
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := stream_one_c hr H G le_rfl hk
  rw [vals_eq]
  exact core_bounds_c hr H G (by rw [val_one]; ring) le_rfl hS hX hSc hXc

/-- alpha = 1/2 from the gains `Gs` with uS = 2 val depth^(-1/2) and the stream controls they give. -/
theorem prenorm_half_of_ctrl (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNCore M Lb E A r (PreNorm.depth (-1/2)))
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ}
    (G : Gs M Lb E (2 * val A r (PreNorm.depth (-1/2))) gE sE tE gA sA tA gB sB tB gO sO tO)
    (ctrl : 2 * val A r (PreNorm.depth (-1/2)) ≤ 0 → UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0 →
      UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0 →
      ∃ S Xs : ℝ → ℝ, UB S 0 ∧ UB Xs 0 ∧ StreamCtrl M E Lb S ∧
        ∀ N : ℝ, 1 ≤ N → ∀ l ≤ Lb N, EQT E (fun N ω => M.xs N ω l) N ≤ Xs N) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] := by
  have hnd : 0 ≤ val A r (PreNorm.depth 1) := val_nonneg_single hr "depth"
  have hvd : val A r (PreNorm.depth (-1/2)) = -1/2 * val A r (PreNorm.depth 1) := by
    rw [val_depth]; push_cast; ring
  have huS0 : 2 * val A r (PreNorm.depth (-1/2)) ≤ 0 := by rw [hvd]; linarith
  have hk : UB (fun N => M.kres N ^ 2 * (Lb N : ℝ)) 0 := by
    have a := ub_of_upper H.kres
    have b := ub_size H.hL
    exact (UB.mul a b (fun N _ => sq_nonneg _) (fun N _ => Nat.cast_nonneg _)).mono (by rw [hvd]; linarith)
  have hLU : UB (fun N => (Lb N : ℝ) * (sA N + tA N + sB N + tB N)) 0 := by
    have s1 : UB (fun N => sA N + tA N + sB N + tB N) (2 * val A r (PreNorm.depth (-1/2))) :=
      ((G.uA.2.1.add G.uA.2.2).add G.uB.2.1).add G.uB.2.2
    have := UB.mul (ub_size H.hL) s1 (fun N _ => Nat.cast_nonneg _) (fun N _ => by
      obtain ⟨_, _, _⟩ := G.nA N; obtain ⟨_, _, _⟩ := G.nB N; positivity)
    exact this.mono (by rw [hvd]; linarith)
  obtain ⟨S, Xs, hS, hX, hSc, hXc⟩ := ctrl huS0 hk hLU
  rw [valsHalf_eq]
  exact core_bounds_c hr H G rfl huS0 hS hX hSc hXc

/-- alpha = 1/2 from the gains under HORTH and HDEPTH (`PNHalf`). -/
theorem prenorm_half_of_gs_hdepth (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNCore M Lb E A r (PreNorm.depth (-1/2)))
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ}
    (G : Gs M Lb E (2 * val A r (PreNorm.depth (-1/2))) gE sE tE gA sA tA gB sB tB gO sO tO)
    (Hh : PNHalf M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] :=
  prenorm_half_of_ctrl hr H G fun huS0 hk hLU =>
    stream_half H.hX H.heps (fun N => (H.pos N).2.2.2.2) G huS0 Hh hk hLU

/-- alpha = 1/2 from the gains under the sign symmetry (which gives HORTH and HDEPTH, `PNHalfS.toHalf`). -/
theorem prenorm_half_of_gs (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNCore M Lb E A r (PreNorm.depth (-1/2)))
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ}
    (G : Gs M Lb E (2 * val A r (PreNorm.depth (-1/2))) gE sE tE gA sA tA gB sB tB gO sO tO)
    (Hs : PNHalfS M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] :=
  prenorm_half_of_gs_hdepth hr H G (Hs.toHalf H.hX H.heps G)

/-- **alpha = 1/2, trained by Muon, under HORTH and HDEPTH.** -/
theorem prenorm_trained_half_muon (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}
    (H : PNCore M Lb E A r (PreNorm.depth (-1/2))) (hM : PNMuon M A r (2 * val A r (PreNorm.depth (-1/2))))
    (Hh : PNHalf M Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r (M.q E Lb i) PreNorm.valsHalf[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_muon hr H hM
  exact prenorm_half_of_gs_hdepth hr H G Hh

/-! ### the symmetry and measurability hypotheses of the absorbed network -/

/-- The gain vector is unchanged by tau. -/
def GainFix {nn : ℝ → ℕ} (g : GainVec Ω nn) (N : ℝ) (τ : Ω N → Ω N) : Prop :=
  ∀ ω, g.G N (τ ω) = g.G N ω ∧ g.Δ N (τ ω) = g.Δ N ω

/-- The gain vector is a.e.-strongly measurable. -/
def GainMeas {nn : ℝ → ℕ} (g : GainVec Ω nn) : Prop :=
  ∀ N, AEStronglyMeasurable (g.G N) volume ∧ AEStronglyMeasurable (g.Δ N) volume

theorem layFix_absorb {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} {g : GainVec Ω nn} {N : ℝ} {τ : Ω N → Ω N}
    (hL : LayFix L N τ) (hg : GainFix g N τ) : LayFix (absorbLayer L g) N τ := by
  intro ω
  obtain ⟨h1, h2, h3⟩ := hL ω
  obtain ⟨g1, g2⟩ := hg ω
  have w : ∀ i j, L.W0 N i j (τ ω) = L.W0 N i j ω := fun i j => congrFun (congrFun h1 i) j
  refine ⟨h1, ?_, ?_⟩
  · funext i j
    show L.G N (τ ω) i j + L.W0 N i j (τ ω) * g.G N (τ ω) j = L.G N ω i j + L.W0 N i j ω * g.G N ω j
    rw [h2, w, g1]
  · funext i j
    show L.ΔW N (τ ω) i j + L.W0 N i j (τ ω) * g.Δ N (τ ω) j = L.ΔW N ω i j + L.W0 N i j ω * g.Δ N ω j
    rw [h3, w, g2]

theorem layMeas_absorb {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} {g : GainVec Ω nn} (hL : LayMeas L) (hg : GainMeas g) :
    LayMeas (absorbLayer L g) := by
  intro N
  obtain ⟨w, G, Δ⟩ := hL N
  obtain ⟨gG, gD⟩ := hg N
  have hc : Continuous (fun p : (Fin (m' N) → Fin (nn N) → ℝ) × (Fin (nn N) → ℝ) => fun i j => p.1 i j * p.2 j) := by
    fun_prop
  refine ⟨w, ?_, ?_⟩
  · have := G.add (hc.comp_aestronglyMeasurable (w.prodMk gG))
    exact this
  · have := Δ.add (hc.comp_aestronglyMeasurable (w.prodMk gD))
    exact this

/-- The alpha = 1/2 hypotheses of the absorbed network from those of the base network and the gain vectors: measurability,
    the event, and for every block the sign symmetry of its second init matrix under which every gain vector's history is
    also invariant. -/
structure PNHalfSG (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (gb : ℕ → GainVec Ω n)
    (gf : GainVec Ω n) : Prop where
  meas : PNMeas M
  gbm : ∀ l, GainMeas (gb l)
  gfm : GainMeas gf
  hEm : ∀ N, MeasurableSet (E N)
  sym : ∀ N, ∀ l < Lb N, ∃ τ : Ω N ≃ᵐ Ω N, BSymAt M E N l τ ∧ ∀ j, GainFix (gb j) N τ

theorem PNMeas.absorb {M : PNNet Ω d0 n m d3} {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n} (h : PNMeas M)
    (hgb : ∀ l, GainMeas (gb l)) (hgf : GainMeas gf) : PNMeas (M.absorb gb gf) :=
  ⟨h.hX, h.hE, fun l => layMeas_absorb (h.hA l) (hgb l), h.hB, layMeas_absorb h.hO hgf⟩

theorem PNHalfSG.toS {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {gb : ℕ → GainVec Ω n}
    {gf : GainVec Ω n} (H : PNHalfSG M Lb E gb gf) : PNHalfS (M.absorb gb gf) Lb E :=
  ⟨H.meas.absorb H.gbm H.gfm, H.hEm, fun N l hl => by
    obtain ⟨τ, hτ, hgf⟩ := H.sym N l hl
    exact ⟨τ, ⟨hτ.mp, hτ.ev, hτ.x0, hτ.fe, fun j => layFix_absorb (hτ.fa j) (hgf j), hτ.fb, hτ.flip⟩⟩⟩

/-- The base-point branch does not read any step or grown part, so absorbing the gains leaves it unchanged. -/
theorem PNNet.b_absorb (M : PNNet Ω d0 n m d3) (gb : ℕ → GainVec Ω n) (gf : GainVec Ω n) (N : ℝ) (ω : Ω N) (l : ℕ) :
    (M.absorb gb gf).b N ω l = M.b N ω l := by
  simp only [PNNet.b, PNNet.xs_absorb]
  rfl

/-- The alpha = 1/2 hypotheses of the absorbed network under HDEPTH: measurability of the matrices and the gain vectors,
    HORTH at the base point (which the gains leave unchanged) and HDEPTH of the init-map parts of the absorbed network's
    propagated changes. -/
structure PNHalfG0 (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (gb : ℕ → GainVec Ω n)
    (gf : GainVec Ω n) : Prop where
  meas : PNMeas M
  gbm : ∀ l, GainMeas (gb l)
  gfm : GainMeas gf
  horth : ∀ N, ∀ l < Lb N, ∫ ω, (E N).indicator (fun ω => crossN (M.xs N ω l) (M.b N ω l)) ω = 0
  hdepth : ∃ κ : ℝ, 0 ≤ κ ∧ ∀ N : ℝ, 1 ≤ N → ∀ j ≤ Lb N,
    ∫ ω, (E N).indicator (fun ω => ms (n N) (fun i => ∑ l ∈ range j, (M.absorb gb gf).dbW N ω l i)) ω
      ≤ κ * ∑ l ∈ range j, ∫ ω, (E N).indicator (fun ω => ms (n N) ((M.absorb gb gf).dbW N ω l)) ω

theorem PNHalfG0.toHalf {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {gb : ℕ → GainVec Ω n}
    {gf : GainVec Ω n} (H : PNHalfG0 M Lb E gb gf) (hEm : ∀ N, MeasurableSet (E N)) : PNHalf (M.absorb gb gf) Lb E :=
  ⟨⟨H.meas.absorb H.gbm H.gfm, fun N l hl => by simp only [PNNet.xs_absorb, PNNet.b_absorb]; exact H.horth N l hl,
    H.hdepth⟩, hEm⟩

/-- Under the absorbed network's gains, the sign symmetry with invariant gain histories gives `PNHalfG0`. -/
theorem PNHalfSG.toG0 {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {gb : ℕ → GainVec Ω n}
    {gf : GainVec Ω n} {uS : ℝ} {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (Hs : PNHalfSG M Lb E gb gf)
    (hX : ∃ Cx, ∀ N ω, ms (d0 N) ((M.absorb gb gf).X0 N ω) ≤ Cx) (heps : 0 < (M.absorb gb gf).eps)
    (G : Gs (M.absorb gb gf) Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO) : PNHalfG0 M Lb E gb gf :=
  ⟨Hs.meas, Hs.gbm, Hs.gfm, fun N l hl => by
    obtain ⟨τ, hτ, -⟩ := Hs.sym N l hl
    exact horth_of_sym hτ, (Hs.toS.toHalf hX heps G).hdepth⟩

/-! ### the theorems -/

variable {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)}

/-- **alpha = 1, Adam on the matrices, Adam on the learned gains.** -/
theorem prenorm_trained_one_gain (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H : PNBase M Lb E A r (PreNorm.width (-1)) (PreNorm.depth (-1))) {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n}
    (hg : PNGainAdam gb gf 0) :
    ∀ i (hi : i < PreNorm.vals.length), ChangeR A r ((M.absorb gb gf).q E Lb i) PreNorm.vals[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base hr H
  have hu : 2 * val A r (PreNorm.width (-1)) + 2 * val A r (PreNorm.width 1) = 0 := by
    rw [val_width (-1)]; push_cast; ring
  rw [hu] at G
  obtain ⟨sA', tA', sO', tO', G'⟩ := gs_absorb G hg
  exact prenorm_one_of_gs hr (H.toCore.absorb M gb gf) G'

/-- **alpha = 1, Muon on the matrices, Adam on the learned gains** (a mixed optimizer). -/
theorem prenorm_trained_one_muon_gain (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H : PNCore M Lb E A r (PreNorm.depth (-1))) (hM : PNMuon M A r 0) {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n}
    (hg : PNGainAdam gb gf 0) :
    ∀ i (hi : i < PreNorm.vals.length), ChangeR A r ((M.absorb gb gf).q E Lb i) PreNorm.vals[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_muon hr H hM
  obtain ⟨sA', tA', sO', tO', G'⟩ := gs_absorb G hg
  exact prenorm_one_of_gs hr (H.absorb M gb gf) G'

/-- **alpha = 1/2, Adam on the matrices and the gains, sign-symmetric history.** -/
theorem prenorm_trained_half_sym_gain (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n}
    (hg : PNGainAdam gb gf (2 * val A r (PreNorm.depth (-1/2)))) (Hs : PNHalfSG M Lb E gb gf) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r ((M.absorb gb gf).q E Lb i) PreNorm.valsHalf[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base hr H
  have hvm : val A r muHalf = -1/2 * val A r (PreNorm.depth 1) + -1 * val A r (PreNorm.width 1) := by
    unfold muHalf
    have := val_pair (A := A) (r := r) "depth" "width" (by decide) (-1/2) (-1)
    push_cast at this
    exact this
  have hvd : val A r (PreNorm.depth (-1/2)) = -1/2 * val A r (PreNorm.depth 1) := by
    rw [val_depth]; push_cast; ring
  have hu : 2 * val A r muHalf + 2 * val A r (PreNorm.width 1) = 2 * val A r (PreNorm.depth (-1/2)) := by
    rw [hvm, hvd]; ring
  rw [hu] at G
  obtain ⟨sA', tA', sO', tO', G'⟩ := gs_absorb G hg
  exact prenorm_half_of_gs hr (H.toCore.absorb M gb gf) G' Hs.toS

/-- **alpha = 1/2, Muon on the matrices, Adam on the learned gains, sign-symmetric history.** -/
theorem prenorm_trained_half_muon_sym_gain (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H : PNCore M Lb E A r (PreNorm.depth (-1/2))) (hM : PNMuon M A r (2 * val A r (PreNorm.depth (-1/2))))
    {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n} (hg : PNGainAdam gb gf (2 * val A r (PreNorm.depth (-1/2))))
    (Hs : PNHalfSG M Lb E gb gf) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r ((M.absorb gb gf).q E Lb i) PreNorm.valsHalf[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_muon hr H hM
  obtain ⟨sA', tA', sO', tO', G'⟩ := gs_absorb G hg
  exact prenorm_half_of_gs hr (H.absorb M gb gf) G' Hs.toS

/-- **alpha = 1/2, Adam on the matrices and the gains, under HORTH and HDEPTH.** -/
theorem prenorm_trained_half_gain (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H : PNBase M Lb E A r muHalf (PreNorm.depth (-1/2))) {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n}
    (hg : PNGainAdam gb gf (2 * val A r (PreNorm.depth (-1/2)))) (Hh : PNHalf (M.absorb gb gf) Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r ((M.absorb gb gf).q E Lb i) PreNorm.valsHalf[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_base hr H
  have hvm : val A r muHalf = -1/2 * val A r (PreNorm.depth 1) + -1 * val A r (PreNorm.width 1) := by
    unfold muHalf
    have := val_pair (A := A) (r := r) "depth" "width" (by decide) (-1/2) (-1)
    push_cast at this
    exact this
  have hvd : val A r (PreNorm.depth (-1/2)) = -1/2 * val A r (PreNorm.depth 1) := by
    rw [val_depth]; push_cast; ring
  have hu : 2 * val A r muHalf + 2 * val A r (PreNorm.width 1) = 2 * val A r (PreNorm.depth (-1/2)) := by
    rw [hvm, hvd]; ring
  rw [hu] at G
  obtain ⟨sA', tA', sO', tO', G'⟩ := gs_absorb G hg
  exact prenorm_half_of_gs_hdepth hr (H.toCore.absorb M gb gf) G' Hh

/-- **alpha = 1/2, Muon on the matrices, Adam on the learned gains, under HORTH and HDEPTH.** -/
theorem prenorm_trained_half_muon_gain (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H : PNCore M Lb E A r (PreNorm.depth (-1/2))) (hM : PNMuon M A r (2 * val A r (PreNorm.depth (-1/2))))
    {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n} (hg : PNGainAdam gb gf (2 * val A r (PreNorm.depth (-1/2))))
    (Hh : PNHalf (M.absorb gb gf) Lb E) :
    ∀ i (hi : i < PreNorm.valsHalf.length), ChangeR A r ((M.absorb gb gf).q E Lb i) PreNorm.valsHalf[i] := by
  obtain ⟨gE, sE, tE, gA, sA, tA, gB, sB, tB, gO, sO, tO, G⟩ := gs_of_muon hr H hM
  obtain ⟨sA', tA', sO', tO', G'⟩ := gs_absorb G hg
  exact prenorm_half_of_gs_hdepth hr (H.absorb M gb gf) G' Hh

/-! ### the Gaussian natural forms -/

/-- **alpha = 1/2, Gaussian init, Muon, under HORTH and HDEPTH** (natural form). -/
theorem prenorm_trained_half_muon_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H0 : PNCore0 M Lb A r (PreNorm.depth (-1/2))) (hM : PNMuon M A r (2 * val A r (PreNorm.depth (-1/2))))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1))
    (Hh : PNHalf0 M Lb (PNEvent Lb Ze Za Zb Zo)) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r (M.q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_half_muon hr ⟨H0, pnHop_of_gauss hg⟩ hM ⟨Hh, measurableSet_pnEvent hme hma hmb hmo⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

/-- **alpha = 1, Gaussian init, Adam, learned gains** (natural form). -/
theorem prenorm_trained_one_gain_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H0 : PNBase0 M Lb A r (PreNorm.width (-1)) (PreNorm.depth (-1))) {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n}
    (hgain : PNGainAdam gb gf 0)
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) :
    (∀ i (hi : i < PreNorm.vals.length),
      ChangeR A r ((M.absorb gb gf).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_one_gain hr ⟨H0, pnHop_of_gauss hg⟩ hgain,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

/-- **alpha = 1, Gaussian init, Muon matrices, Adam gains** (natural form). -/
theorem prenorm_trained_one_muon_gain_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H0 : PNCore0 M Lb A r (PreNorm.depth (-1))) (hM : PNMuon M A r 0) {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n}
    (hgain : PNGainAdam gb gf 0)
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1)) :
    (∀ i (hi : i < PreNorm.vals.length),
      ChangeR A r ((M.absorb gb gf).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.vals[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_one_muon_gain hr ⟨H0, pnHop_of_gauss hg⟩ hM hgain,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

/-- **alpha = 1/2, Gaussian init, Adam, learned gains, sign-symmetric history** (natural form). -/
theorem prenorm_trained_half_sym_gain_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H0 : PNBase0 M Lb A r muHalf (PreNorm.depth (-1/2))) {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n}
    (hgain : PNGainAdam gb gf (2 * val A r (PreNorm.depth (-1/2))))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1))
    (hmeas : PNMeas M) (hgm : ∀ l, GainMeas (gb l)) (hfm : GainMeas gf)
    (hsym : ∀ N, ∀ l < Lb N, ∃ τ : Ω N ≃ᵐ Ω N, BSymAt M (PNEvent Lb Ze Za Zb Zo) N l τ ∧ ∀ j, GainFix (gb j) N τ) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((M.absorb gb gf).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_half_sym_gain hr ⟨H0, pnHop_of_gauss hg⟩ hgain
      ⟨hmeas, hgm, hfm, measurableSet_pnEvent hme hma hmb hmo, hsym⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

/-- **alpha = 1/2, Gaussian init, Muon matrices, Adam gains, sign-symmetric history** (natural form). -/
theorem prenorm_trained_half_muon_sym_gain_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H0 : PNCore0 M Lb A r (PreNorm.depth (-1/2))) (hM : PNMuon M A r (2 * val A r (PreNorm.depth (-1/2))))
    {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n} (hgain : PNGainAdam gb gf (2 * val A r (PreNorm.depth (-1/2))))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1))
    (hmeas : PNMeas M) (hgm : ∀ l, GainMeas (gb l)) (hfm : GainMeas gf)
    (hsym : ∀ N, ∀ l < Lb N, ∃ τ : Ω N ≃ᵐ Ω N, BSymAt M (PNEvent Lb Ze Za Zb Zo) N l τ ∧ ∀ j, GainFix (gb j) N τ) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((M.absorb gb gf).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_half_muon_sym_gain hr ⟨H0, pnHop_of_gauss hg⟩ hM hgain
      ⟨hmeas, hgm, hfm, measurableSet_pnEvent hme hma hmb hmo, hsym⟩,
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

/-- **alpha = 1/2, Gaussian init, Adam, learned gains, under HORTH and HDEPTH** (natural form). -/
theorem prenorm_trained_half_gain_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H0 : PNBase0 M Lb A r muHalf (PreNorm.depth (-1/2))) {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n}
    (hgain : PNGainAdam gb gf (2 * val A r (PreNorm.depth (-1/2))))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1))
    (Hh : PNHalfG0 M Lb (PNEvent Lb Ze Za Zb Zo) gb gf) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((M.absorb gb gf).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_half_gain hr ⟨H0, pnHop_of_gauss hg⟩ hgain (Hh.toHalf (measurableSet_pnEvent hme hma hmb hmo)),
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

/-- **alpha = 1/2, Gaussian init, Muon matrices, Adam gains, under HORTH and HDEPTH** (natural form). -/
theorem prenorm_trained_half_muon_gain_natural (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3}
    (H0 : PNCore0 M Lb A r (PreNorm.depth (-1/2))) (hM : PNMuon M A r (2 * val A r (PreNorm.depth (-1/2))))
    {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n} (hgain : PNGainAdam gb gf (2 * val A r (PreNorm.depth (-1/2))))
    {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo)
    (hme : ∀ N i j, Measurable (Ze N i j)) (hma : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Za l N i j))
    (hmb : ∀ N, ∀ l < Lb N, ∀ i j, Measurable (Zb l N i j)) (hmo : ∀ N i j, Measurable (Zo N i j))
    (hinde : ∀ N, iIndepFun (fun q : Fin (n N) × Fin (d0 N) => Ze N q.1 q.2))
    (hlawe : ∀ N i j, HasLaw (Ze N i j) (gaussianReal 0 1))
    (hinda : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (m N) × Fin (n N) => Za l N q.1 q.2))
    (hlawa : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Za l N i j) (gaussianReal 0 1))
    (hindb : ∀ N, ∀ l < Lb N, iIndepFun (fun q : Fin (n N) × Fin (m N) => Zb l N q.1 q.2))
    (hlawb : ∀ N, ∀ l < Lb N, ∀ i j, HasLaw (Zb l N i j) (gaussianReal 0 1))
    (hindo : ∀ N, iIndepFun (fun q : Fin (d3 N) × Fin (n N) => Zo N q.1 q.2))
    (hlawo : ∀ N i j, HasLaw (Zo N i j) (gaussianReal 0 1))
    (Hh : PNHalfG0 M Lb (PNEvent Lb Ze Za Zb Zo) gb gf) :
    (∀ i (hi : i < PreNorm.valsHalf.length),
      ChangeR A r ((M.absorb gb gf).q (PNEvent Lb Ze Za Zb Zo) Lb i) PreNorm.valsHalf[i]) ∧
    (∀ N : ℝ, volume (PNEvent Lb Ze Za Zb Zo N)ᶜ ≤ ENNReal.ofReal ((9 * Real.exp (-8)) ^ (d0 N + n N))
      + (Lb N : ENNReal) * (2 * ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + m N)))
      + ENNReal.ofReal ((9 * Real.exp (-8)) ^ (n N + d3 N))) :=
  ⟨prenorm_trained_half_muon_gain hr ⟨H0, pnHop_of_gauss hg⟩ hM hgain
      (Hh.toHalf (measurableSet_pnEvent hme hma hmb hmo)),
    measure_pnEvent_compl hinde hlawe hinda hlawa hindb hlawb hindo hlawo⟩

end TensorEngine.Rules.TrainedDeep
