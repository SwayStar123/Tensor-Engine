/- Every layer's gains at every draw on the operator-norm event, from `PNBase`, and their bounds along the ray: the init
   matrices' operator-norm gains are O(1) (for the readout too: the spectral reading), the steps' and grown parts' gains
   are O(N^uS) for the blocks (uS = 2 val mu + 2 val width: 0 at alpha = 1, -val depth at alpha = 1/2) and O(1) for the
   embedding and readout. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.TrainedDeep.Hyp
import TensorEngine.Proofs.TrainedDeep.StreamBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {d0 n m d3 : ℝ → ℕ}

/-- The gains of every layer on E, with their nonnegativity and their bounds along the ray (blocks' step and grown
    gains with exponent uS). -/
structure Gs (M : PNNet Ω d0 n m d3) (Lb : ℝ → ℕ) (E : ∀ N, Set (Ω N)) (uS : ℝ)
    (gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ) : Prop where
  ge : ∀ N, ∀ ω ∈ E N, Gains (M.We.kf N) (M.We.W0' N ω) (M.We.G N ω) (M.We.ΔW N ω) (gE N) (sE N) (tE N)
  gb : ∀ N, ∀ ω ∈ E N, ∀ l < Lb N, M.BlockGains N ω l (gA N) (sA N) (tA N) (gB N) (sB N) (tB N)
  go : ∀ N, ∀ ω ∈ E N, Gains (M.Wo.kf N) (M.Wo.W0' N ω) (M.Wo.G N ω) (M.Wo.ΔW N ω) (gO N) (sO N) (tO N)
  nE : ∀ N, 0 ≤ gE N ∧ 0 ≤ sE N ∧ 0 ≤ tE N
  nA : ∀ N, 0 ≤ gA N ∧ 0 ≤ sA N ∧ 0 ≤ tA N
  nB : ∀ N, 0 ≤ gB N ∧ 0 ≤ sB N ∧ 0 ≤ tB N
  nO : ∀ N, 0 ≤ gO N ∧ 0 ≤ sO N ∧ 0 ≤ tO N
  uE : UB gE 0 ∧ UB sE 0 ∧ UB tE 0
  uA : UB gA 0 ∧ UB sA uS ∧ UB tA uS
  uB : UB gB 0 ∧ UB sB uS ∧ UB tB uS
  uO : UB gO 0 ∧ UB sO 0 ∧ UB tO 0

variable {A : Finset String} {r : String → ℝ}

theorem ub_gOp {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) {vk vs vf : ℝ} (hk : UB (fun N => L.kf N ^ 2) vk)
    (hs : UB (fun N => L.sd N ^ 2) vs) (hf : UB (fun N => (nn N : ℝ) + (nn N : ℝ) ^ 2 / m' N) vf) :
    UB (gOp L) (vk + vs + vf) := by
  have h := UB.mul (UB.mul hk (UB.const_mul 64 (by norm_num) hs) (fun N _ => sq_nonneg _)
    (fun N _ => by positivity)) hf (fun N _ => by positivity) (fun N _ => by positivity)
  exact h.of_le fun N _ => le_of_eq (by unfold gOp; ring)

theorem ub_gEnt {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (B : ℝ → ℝ) {vk vb vn : ℝ}
    (hk : UB (fun N => L.kf N ^ 2) vk) (hb : UB (fun N => B N ^ 2) vb) (hn : UB (fun N => (nn N : ℝ) ^ 2) vn) :
    UB (gEnt L B) (vk + vb + vn) := by
  have h := UB.mul (UB.mul hk hb (fun N _ => sq_nonneg _) (fun N _ => sq_nonneg _)) hn
    (fun N _ => by positivity) (fun N _ => by positivity)
  exact h.of_le fun N _ => le_of_eq (by unfold gEnt; ring)

theorem ub_sq_mul {mm : ℝ → ℝ} {v : ℝ} (c : ℝ) (h : UB (fun N => mm N ^ 2) v) :
    UB (fun N => (mm N * c) ^ 2) v :=
  (UB.const_mul (c ^ 2) (sq_nonneg c) h).of_le fun N _ => le_of_eq (by ring)

theorem ub_sq_mul2 {mm : ℝ → ℝ} {v : ℝ} (t c : ℝ) (h : UB (fun N => mm N ^ 2) v) :
    UB (fun N => (t * mm N * c) ^ 2) v :=
  (UB.const_mul ((t * c) ^ 2) (sq_nonneg _) h).of_le fun N _ => le_of_eq (by ring)

theorem gOp_congr {m' nn : ℝ → ℕ} (L L' : LinLayer Ω m' nn) (hk : L.kf = L'.kf) (hs : L.sd = L'.sd) :
    gOp L = gOp L' := by
  funext N; unfold gOp; rw [hk, hs]

theorem gEnt_congr {m' nn : ℝ → ℕ} (L L' : LinLayer Ω m' nn) (B : ℝ → ℝ) (hk : L.kf = L'.kf) :
    gEnt L B = gEnt L' B := by
  funext N; unfold gEnt; rw [hk]

/-- A hidden layer (fan-in and fan-out Θ(N^width)) of the engine's scales trained by Adam: gOp = O(1), the step's and
    grown part's gEnt O(N^(2 val mu + 2 val width)). -/
theorem ub_hidden {m' nn : ℝ → ℕ} {L : LinLayer Ω m' nn} (hm : SizeTheta A r m' (PreNorm.width 1))
    (hn : SizeTheta A r nn (PreNorm.width 1)) (hk : Upper A r (fun N => L.kf N ^ 2) one)
    (hs : Upper A r (fun N => L.sd N ^ 2) (PreNorm.width (-1/2))) {mu : Exp} {mm : ℝ → ℝ}
    (hmm : Upper A r (fun N => mm N ^ 2) mu) (t β : ℝ) :
    UB (gOp L) 0 ∧ UB (gEnt L fun N => mm N * β) (2 * val A r mu + 2 * val A r (PreNorm.width 1)) ∧
      UB (gEnt L fun N => t * mm N * β) (2 * val A r mu + 2 * val A r (PreNorm.width 1)) := by
  have v1 : val A r (PreNorm.width (-1/2)) = -1/2 * val A r (PreNorm.width 1) := by rw [val_width]; push_cast; ring
  have hk' := ub_of_upper hk
  rw [val_one] at hk'
  have hs' := ub_of_upper hs
  rw [v1] at hs'
  have hf := ub_fan hn hm (w := val A r (PreNorm.width 1)) le_rfl (by linarith)
  have hn2 := (ub_size hn).pow_two (size_nonneg nn)
  have hm' := ub_of_upper hmm
  refine ⟨(ub_gOp L hk' hs' hf).mono (by linarith), (ub_gEnt L _ hk' (ub_sq_mul β hm') hn2).mono (by linarith),
    (ub_gEnt L _ hk' (ub_sq_mul2 t β hm') hn2).mono (by linarith)⟩

/-- **The gains of every layer from the base hypotheses.** -/
theorem gs_of_base (hr : ∀ a, 0 ≤ r a) {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {mu kexp : Exp}
    (H : PNBase M Lb E A r mu kexp) :
    ∃ gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ,
      Gs M Lb E (2 * val A r mu + 2 * val A r (PreNorm.width 1)) gE sE tE gA sA tA gB sB tB gO sO tO := by
  obtain ⟨b1, b2, ε, t, ηE, ηA, ηB, ηO, mE, mA, mB, mO, hb1, hb1', hb2, hb2', hε, ht, hη, aE, aA, aB, aO, hmE, hmA, hmB,
    hmO⟩ := H.adam
  set β := Actions.adamCSMax b1 b2 t
  have vw0 : 0 ≤ val A r (PreNorm.width 1) := val_nonneg_single hr "width"
  have v1 : val A r (PreNorm.width (-1/2)) = -1/2 * val A r (PreNorm.width 1) := by rw [val_width]; push_cast; ring
  have v2 : val A r (PreNorm.width (-1)) = -1 * val A r (PreNorm.width 1) := by rw [val_width]; push_cast; ring
  have v0 : val A r one = 0 := val_one A r
  have hEe := fun N ω => adamStep_entries aE hb1 hb1' hb2 hb2' hε ht mE (fun s h1 h2 N => (hη s h1 h2 N).1) N ω
  have hAe := fun l N ω => adamStep_entries (aA l) hb1 hb1' hb2 hb2' hε ht mA (fun s h1 h2 N => (hη s h1 h2 N).2.1) N ω
  have hBe := fun l N ω => adamStep_entries (aB l) hb1 hb1' hb2 hb2' hε ht mB
    (fun s h1 h2 N => (hη s h1 h2 N).2.2.1) N ω
  have hOe := fun N ω => adamStep_entries aO hb1 hb1' hb2 hb2' hε ht mO (fun s h1 h2 N => (hη s h1 h2 N).2.2.2) N ω
  refine ⟨gOp M.We, gEnt M.We (fun N => mE N * β), gEnt M.We (fun N => t * mE N * β),
    gOp (M.Wa 0), gEnt (M.Wa 0) (fun N => mA N * β), gEnt (M.Wa 0) (fun N => t * mA N * β),
    gOp (M.Wb 0), gEnt (M.Wb 0) (fun N => mB N * β), gEnt (M.Wb 0) (fun N => t * mB N * β),
    gOp M.Wo, gEnt M.Wo (fun N => mO N * β), gEnt M.Wo (fun N => t * mO N * β), ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_,
    ?_, ?_⟩
  · intro N ω hω
    exact gains_of (H.pos N).2.1 (H.pos N).1 (M.We.kf N) (M.We.sd N) (mE N * β) (t * mE N * β) _ _ _ (H.hop N ω hω).1 (hEe N ω).1 (hEe N ω).2
  · intro N ω hω l hl
    obtain ⟨hopA, hopB⟩ := (H.hop N ω hω).2.1 l hl
    have gA := gains_of (H.pos N).2.2.1 (H.pos N).2.1 ((M.Wa l).kf N) ((M.Wa l).sd N) (mA N * β) (t * mA N * β) _ _ _ hopA (hAe l N ω).1 (hAe l N ω).2
    have gB := gains_of (H.pos N).2.1 (H.pos N).2.2.1 ((M.Wb l).kf N) ((M.Wb l).sd N) (mB N * β) (t * mB N * β) _ _ _ hopB (hBe l N ω).1 (hBe l N ω).2
    have eA := gOp_congr (M.Wa l) (M.Wa 0) (H.blkA l).1 (H.blkA l).2
    have eB := gOp_congr (M.Wb l) (M.Wb 0) (H.blkB l).1 (H.blkB l).2
    have eA1 := gEnt_congr (M.Wa l) (M.Wa 0) (fun N => mA N * β) (H.blkA l).1
    have eA2 := gEnt_congr (M.Wa l) (M.Wa 0) (fun N => t * mA N * β) (H.blkA l).1
    have eB1 := gEnt_congr (M.Wb l) (M.Wb 0) (fun N => mB N * β) (H.blkB l).1
    have eB2 := gEnt_congr (M.Wb l) (M.Wb 0) (fun N => t * mB N * β) (H.blkB l).1
    refine ⟨?_, ?_⟩
    · rw [← eA, ← eA1, ← eA2]; exact gA
    · rw [← eB, ← eB1, ← eB2]; exact gB
  · intro N ω hω
    exact gains_of (H.pos N).2.2.2.1 (H.pos N).2.1 (M.Wo.kf N) (M.Wo.sd N) (mO N * β) (t * mO N * β) _ _ _ (H.hop N ω hω).2.2 (hOe N ω).1 (hOe N ω).2
  · exact fun N => ⟨gOp_nonneg _ _, gEnt_nonneg _ _ _, gEnt_nonneg _ _ _⟩
  · exact fun N => ⟨gOp_nonneg _ _, gEnt_nonneg _ _ _, gEnt_nonneg _ _ _⟩
  · exact fun N => ⟨gOp_nonneg _ _, gEnt_nonneg _ _ _, gEnt_nonneg _ _ _⟩
  · exact fun N => ⟨gOp_nonneg _ _, gEnt_nonneg _ _ _, gEnt_nonneg _ _ _⟩
  · -- embedding
    have hk := ub_of_upper H.kE
    have hd2 := (ub_size H.hd0).pow_two (size_nonneg d0)
    rw [v0] at hk hd2
    have hf := ub_fan H.hd0 H.hn (w := 0) (by rw [v0]) (by rw [v0]; linarith)
    have hs := ub_of_upper H.sE
    rw [v0] at hs
    have hmE' := ub_of_upper hmE
    rw [v0] at hmE'
    refine ⟨(ub_gOp M.We hk hs hf).mono (by norm_num),
      (ub_gEnt M.We (fun N => mE N * β) hk (ub_sq_mul β hmE') hd2).mono (by norm_num),
      (ub_gEnt M.We (fun N => t * mE N * β) hk (ub_sq_mul2 t β hmE') hd2).mono (by norm_num)⟩
  · -- the blocks' first layer
    have h := ub_hidden H.hm H.hn H.kA H.sA hmA t β
    exact ⟨h.1.mono (by linarith), h.2.1.mono (by linarith), h.2.2.mono (by linarith)⟩
  · -- the blocks' second layer
    have h := ub_hidden H.hn H.hm H.kB H.sB hmB t β
    exact ⟨h.1.mono (by linarith), h.2.1.mono (by linarith), h.2.2.mono (by linarith)⟩
  · -- the readout
    have hk := ub_of_upper H.kO
    rw [v0] at hk
    have hs := ub_of_upper H.sO
    rw [v2] at hs
    have hf := ub_fan H.hn H.hd3 (w := 2 * val A r (PreNorm.width 1)) (by linarith) (by rw [v0]; linarith)
    have hn2 := (ub_size H.hn).pow_two (size_nonneg n)
    have hm' := ub_of_upper hmO
    rw [v2] at hm'
    refine ⟨(ub_gOp M.Wo hk hs hf).mono (by linarith),
      (ub_gEnt M.Wo (fun N => mO N * β) hk (ub_sq_mul β hm') hn2).mono (by linarith),
      (ub_gEnt M.Wo (fun N => t * mO N * β) hk (ub_sq_mul2 t β hm') hn2).mono
        (by linarith)⟩

end TensorEngine.Rules.TrainedDeep
