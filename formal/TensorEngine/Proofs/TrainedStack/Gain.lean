/- Learned RMS-norm gains in the trained pre-norm stack. A gain vector g (init 1) multiplies the norm's output
   elementwise, g ⊙ rmsnorm(x), and the next linear op reads it: A (g ⊙ u) = (A diag g) u. At the base point g = 1, and
   training moves g by a grown part and a last step (as every other parameter), so to first order the next layer's
   effective weights are A0 + (G_A + W0 diag(G_g)) + (ΔA + W0 diag(Δ_g)): the gain is ABSORBED into the layer that reads
   it, whose grown part and step gain the extra terms `W0 diag(G_g)` and `W0 diag(Δ_g)` (the model's channel
   decomposition then treats them like any other grown part and step; the cross terms ΔA diag(Δ_g) are second order and
   dropped as the model drops dW dx). The stack theorems read each layer only through its gains on arbitrary vectors
   (`Gs`), so they apply to the absorbed network as soon as the absorbed layers have the gains of the engine's scales:
   ms(k W0 diag(d) v) <= gW max|d|² ms v (the init matrix's operator-norm gain times the gain vector's entry bound).
   Every block's norm gain feeds W_a,l; the final norm's gain feeds W_out. The gain vectors are trained by Adam with
   bounded entries (the vector analogue of `AdamStep`); the matrices by Adam (`PNAdam`) or Muon (`PNMuon`): a mixed
   optimizer statement for the Muon case. -/
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.TrainedDeep.GainsRay
import TensorEngine.Proofs.TrainedDeep.Gauss
import TensorEngine.Proofs.TrainedDeep.HypCore

set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option linter.unusedSectionVars false

open MeasureTheory ProbabilityTheory Finset

namespace TensorEngine.Rules.TrainedDeep

open TensorEngine.Rules Exp

variable {Ω : ℝ → Type} {d0 n m d3 : ℝ → ℕ}

/-! ### the absorbed network -/

/-- A learned gain's change: its grown part and its last step (the gain is 1 at the base point). -/
structure GainVec (Ω : ℝ → Type) (n : ℝ → ℕ) where
  G : ∀ N, Ω N → Fin (n N) → ℝ
  Δ : ∀ N, Ω N → Fin (n N) → ℝ

/-- The layer that reads a normed tensor carrying the gain g: the gain's change enters as `W0 diag(g)` in the layer's grown
    part and step. -/
def absorbLayer {m' nn : ℝ → ℕ} (L : LinLayer Ω m' nn) (g : GainVec Ω nn) : LinLayer Ω m' nn :=
  { L with
    G := fun N ω i j => L.G N ω i j + L.W0 N i j ω * g.G N ω j
    ΔW := fun N ω i j => L.ΔW N ω i j + L.W0 N i j ω * g.Δ N ω j }

/-- The stack with learned gains `gb l` (block l's norm, read by W_a,l) and `gf` (the final norm, read by W_out), absorbed
    into the layers that read them. -/
def PNNet.absorb (M : PNNet Ω d0 n m d3) (gb : ℕ → GainVec Ω n) (gf : GainVec Ω n) : PNNet Ω d0 n m d3 :=
  { M with Wa := fun l => absorbLayer (M.Wa l) (gb l), Wo := absorbLayer M.Wo gf }

section Absorb

variable (M : PNNet Ω d0 n m d3) (gb : ℕ → GainVec Ω n) (gf : GainVec Ω n)

/-- The base-point stream does not read any step or grown part, so absorbing the gains leaves it unchanged. -/
theorem PNNet.xs_absorb (N : ℝ) (ω : Ω N) (l : ℕ) : (M.absorb gb gf).xs N ω l = M.xs N ω l := by
  induction l with
  | zero => rfl
  | succ l ih =>
    have hb : (M.absorb gb gf).b N ω l = M.b N ω l := by
      simp only [PNNet.b, ih]; rfl
    rw [PNNet.xs_succ, PNNet.xs_succ, ih, hb]
    rfl

theorem PNNet.f_absorb (L : ℕ) (N : ℝ) (ω : Ω N) : (M.absorb gb gf).f L N ω = M.f L N ω := by
  simp only [PNNet.f, PNNet.xs_absorb]
  rfl

variable {Lb : ℝ → ℕ} {E : ∀ N, Set (Ω N)} {A : Finset String} {r : String → ℝ} {kexp : Exp}
variable [∀ N, MeasureSpace (Ω N)]

theorem PNCore0.absorb (H : PNCore0 M Lb A r kexp) : PNCore0 (M.absorb gb gf) Lb A r kexp :=
  { H with
    hindO := fun N i => by
      have := H.hindO N i
      simp only [PNNet.f_absorb]
      exact this
    hfm := fun N j => by
      simp only [PNNet.f_absorb]
      exact H.hfm N j }

theorem PNCore.absorb (H : PNCore M Lb E A r kexp) : PNCore (M.absorb gb gf) Lb E A r kexp :=
  ⟨H.toPNCore0.absorb M gb gf, H.hop⟩

theorem PNIsGauss.absorb {Ze : ∀ N, Fin (n N) → Fin (d0 N) → Ω N → ℝ} {Za : ℕ → ∀ N, Fin (m N) → Fin (n N) → Ω N → ℝ}
    {Zb : ℕ → ∀ N, Fin (n N) → Fin (m N) → Ω N → ℝ} {Zo : ∀ N, Fin (d3 N) → Fin (n N) → Ω N → ℝ}
    (hg : PNIsGauss M Lb Ze Za Zb Zo) : PNIsGauss (M.absorb gb gf) Lb Ze Za Zb Zo := hg

end Absorb

/-! ### the gains of an absorbed layer -/

/-- A coordinatewise-scaled vector: ms(d ⊙ v) <= c² ms v when |d| <= c. -/
theorem ms_dmul_le (nn : ℕ) (d v : Fin nn → ℝ) (c : ℝ) (hd : ∀ j, |d j| ≤ c) :
    ms nn (fun j => d j * v j) ≤ c ^ 2 * ms nn v := by
  simp only [ms, Ops.meanSquare_eq]
  rw [← mul_div_assoc]
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun j _ => ?_
  have h : (d j) ^ 2 ≤ c ^ 2 := by
    calc (d j) ^ 2 = |d j| ^ 2 := (sq_abs _).symm
      _ ≤ c ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hd j) 2
  calc (d j * v j) ^ 2 = (d j) ^ 2 * (v j) ^ 2 := by ring
    _ ≤ c ^ 2 * (v j) ^ 2 := mul_le_mul_of_nonneg_right h (sq_nonneg _)

/-- **The gains of a layer that has absorbed a gain vector**: the step and the grown part gain `W0 diag(d)`, which acts as
    the init matrix's gain times the vector's entry bound squared. -/
theorem gains_absorb {m' nn : ℕ} (k : ℝ) (W0 G ΔW : Fin m' → Fin nn → ℝ) (gG gD : Fin nn → ℝ)
    (gW sW tW cS cT : ℝ) (h : Gains k W0 G ΔW gW sW tW) (hS : ∀ j, |gD j| ≤ cS) (hT : ∀ j, |gG j| ≤ cT) :
    Gains k W0 (fun i j => G i j + W0 i j * gG j) (fun i j => ΔW i j + W0 i j * gD j) gW
      (2 * sW + 2 * gW * cS ^ 2) (2 * tW + 2 * gW * cT ^ 2) := by
  have key : ∀ (X : Fin m' → Fin nn → ℝ) (d : Fin nn → ℝ) (c s : ℝ),
      (∀ v, ms m' (Ops.linear k X v) ≤ s * ms nn v) → (∀ j, |d j| ≤ c) → ∀ v : Fin nn → ℝ,
      ms m' (Ops.linear k (fun i j => X i j + W0 i j * d j) v) ≤ (2 * s + 2 * gW * c ^ 2) * ms nn v := by
    intro X d c s hX hd v
    have e : Ops.linear k (fun i j => X i j + W0 i j * d j) v
        = fun i => Ops.linear k X v i + Ops.linear k W0 (fun j => d j * v j) i := by
      funext i
      simp only [Ops.linear_apply]
      rw [← add_mul, ← Finset.sum_add_distrib]
      congr 1
      exact Finset.sum_congr rfl fun j _ => by ring
    rw [e]
    refine (ms_add2 _ _ _).trans ?_
    have a := hX v
    have b := h.g0 (fun j => d j * v j)
    have c' := ms_dmul_le nn d v c hd
    have b' : ms m' (Ops.linear k W0 (fun j => d j * v j)) ≤ gW * (c ^ 2 * ms nn v) :=
      b.trans (mul_le_mul_of_nonneg_left c' h.n0)
    nlinarith
  refine ⟨h.g0, key _ _ _ _ h.gs hS, key _ _ _ _ h.gt hT, h.n0, ?_, ?_⟩
  · have := h.ns; have := h.n0; positivity
  · have := h.nt; have := h.n0; positivity

/-! ### the gain vectors' history -/

/-- A gain vector's step at count t >= 1 is -η_t adamDir(g) entrywise and its grown part the sum of the earlier steps, for
    some gradient sequence of each entry (ANY sequence). -/
def AdamVec {nn : ℝ → ℕ} (g : GainVec Ω nn) (b1 b2 ε : ℝ) (t : ℕ) (η : ℕ → ℝ → ℝ) : Prop :=
  ∃ gr : ∀ N, Ω N → Fin (nn N) → ℕ → ℝ,
    (∀ N ω j, g.Δ N ω j = -(η t N) * Actions.adamDir b1 b2 ε (gr N ω j) t) ∧
    (∀ N ω j, g.G N ω j = -∑ s ∈ Finset.Ico 1 t, η s N * Actions.adamDir b1 b2 ε (gr N ω j) s)

theorem adamVec_entries {nn : ℝ → ℕ} {g : GainVec Ω nn} {b1 b2 ε : ℝ} {t : ℕ} {η : ℕ → ℝ → ℝ}
    (h : AdamVec g b1 b2 ε t η) (hb1 : 0 ≤ b1) (hb1' : b1 < 1) (hb2 : 0 < b2) (hb2' : b2 < 1)
    (hε : 0 ≤ ε) (ht : 1 ≤ t)
    (ηm : ℝ → ℝ) (hη : ∀ s, 1 ≤ s → s ≤ t → ∀ N, |η s N| ≤ ηm N) (N : ℝ) (ω : Ω N) :
    (∀ j, |g.Δ N ω j| ≤ ηm N * Actions.adamCSMax b1 b2 t) ∧
    (∀ j, |g.G N ω j| ≤ t * ηm N * Actions.adamCSMax b1 b2 t) := by
  obtain ⟨gr, hΔ, hG⟩ := h
  have hB : 0 ≤ Actions.adamCSMax b1 b2 t :=
    (Real.sqrt_nonneg _).trans (Actions.adamCS_le_adamCSMax le_rfl)
  have hm0 : 0 ≤ ηm N := le_trans (abs_nonneg _) (hη t ht le_rfl N)
  refine ⟨fun j => ?_, fun j => ?_⟩
  · rw [hΔ, abs_mul, abs_neg]
    exact mul_le_mul (hη t ht le_rfl N)
      ((Actions.abs_adamDir_le_cs hb1 hb1' hb2 hb2' hε _ ht).trans (Actions.adamCS_le_adamCSMax le_rfl))
      (abs_nonneg _) hm0
  · rw [hG, abs_neg]
    calc |∑ s ∈ Finset.Ico 1 t, η s N * Actions.adamDir b1 b2 ε (gr N ω j) s|
        ≤ ∑ s ∈ Finset.Ico 1 t, |η s N * Actions.adamDir b1 b2 ε (gr N ω j) s| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ _s ∈ Finset.Ico 1 t, ηm N * Actions.adamCSMax b1 b2 t := Finset.sum_le_sum fun s hs => by
          rw [abs_mul]
          have hs' := Finset.mem_Ico.1 hs
          exact mul_le_mul (hη s hs'.1 hs'.2.le N)
            ((Actions.abs_adamDir_le_cs hb1 hb1' hb2 hb2' hε _ hs'.1).trans
              (Actions.adamCS_le_adamCSMax hs'.2.le)) (abs_nonneg _) hm0
      _ = (t - 1 : ℕ) * (ηm N * Actions.adamCSMax b1 b2 t) := by simp
      _ ≤ t * ηm N * Actions.adamCSMax b1 b2 t := by
          have : ((t - 1 : ℕ) : ℝ) ≤ t := by exact_mod_cast Nat.sub_le t 1
          have := mul_nonneg hm0 hB
          nlinarith

/-- The gains are trained by Adam: every block's gain vector and the final norm's, for t >= 1 steps, with learning rates
    |η_s| <= m of each group whose squares have the engine's scales: the blocks' gains N^uS (0 at alpha = 1, depth^-1 at
    alpha = 1/2), the final gain 1. -/
def PNGainAdam (gb : ℕ → GainVec Ω n) (gf : GainVec Ω n) (uS : ℝ) : Prop :=
  ∃ (b1 b2 ε : ℝ) (t : ℕ) (ηB ηF : ℕ → ℝ → ℝ) (mB mF : ℝ → ℝ),
    0 ≤ b1 ∧ b1 < 1 ∧ 0 < b2 ∧ b2 < 1 ∧ 0 ≤ ε ∧ 1 ≤ t ∧
    (∀ s, 1 ≤ s → s ≤ t → ∀ N, |ηB s N| ≤ mB N ∧ |ηF s N| ≤ mF N) ∧
    (∀ l, AdamVec (gb l) b1 b2 ε t ηB) ∧ AdamVec gf b1 b2 ε t ηF ∧
    UB (fun N => mB N ^ 2) uS ∧ UB (fun N => mF N ^ 2) 0

/-- **The absorbed network's gains**: from the base network's gains and the gain vectors' Adam history. -/
theorem gs_absorb {M : PNNet Ω d0 n m d3} {Lb : ℝ → ℕ} [∀ N, MeasureSpace (Ω N)] {E : ∀ N, Set (Ω N)} {uS : ℝ}
    {gE sE tE gA sA tA gB sB tB gO sO tO : ℝ → ℝ} (G : Gs M Lb E uS gE sE tE gA sA tA gB sB tB gO sO tO)
    {gb : ℕ → GainVec Ω n} {gf : GainVec Ω n} (hg : PNGainAdam gb gf uS) :
    ∃ sA' tA' sO' tO' : ℝ → ℝ, Gs (M.absorb gb gf) Lb E uS gE sE tE gA sA' tA' gB sB tB gO sO' tO' := by
  obtain ⟨b1, b2, ε, t, ηB, ηF, mB, mF, hb1, hb1', hb2, hb2', hε, ht, hη, aB, aF, uB', uF'⟩ := hg
  set β := Actions.adamCSMax b1 b2 t
  have eB := fun l N ω => adamVec_entries (aB l) hb1 hb1' hb2 hb2' hε ht mB
    (fun s h1 h2 N => (hη s h1 h2 N).1) N ω
  have eF := fun N ω => adamVec_entries aF hb1 hb1' hb2 hb2' hε ht mF
    (fun s h1 h2 N => (hη s h1 h2 N).2) N ω
  have htR : (0 : ℝ) ≤ t := Nat.cast_nonneg _
  refine ⟨fun N => 2 * sA N + 2 * gA N * (mB N * β) ^ 2, fun N => 2 * tA N + 2 * gA N * (t * mB N * β) ^ 2,
    fun N => 2 * sO N + 2 * gO N * (mF N * β) ^ 2, fun N => 2 * tO N + 2 * gO N * (t * mF N * β) ^ 2, ?_⟩
  refine ⟨G.ge, ?_, ?_, G.nE, ?_, G.nB, ?_, G.uE, ?_, G.uB, ?_⟩
  · intro N ω hω l hl
    obtain ⟨hA, hBl⟩ := G.gb N ω hω l hl
    exact ⟨gains_absorb _ _ _ _ _ _ _ _ _ _ _ hA (eB l N ω).1 (eB l N ω).2, hBl⟩
  · intro N ω hω
    exact gains_absorb _ _ _ _ _ _ _ _ _ _ _ (G.go N ω hω) (eF N ω).1 (eF N ω).2
  · intro N
    obtain ⟨a1, a2, a3⟩ := G.nA N
    refine ⟨a1, ?_, ?_⟩ <;> positivity
  · intro N
    obtain ⟨a1, a2, a3⟩ := G.nO N
    refine ⟨a1, ?_, ?_⟩ <;> positivity
  · obtain ⟨u1, u2, u3⟩ := G.uA
    have h1 : UB (fun N => gA N * (mB N * β) ^ 2) (0 + uS) :=
      UB.mul u1 (ub_sq_mul β uB') (fun N _ => (G.nA N).1) (fun N _ => sq_nonneg _)
    have h2 : UB (fun N => gA N * (t * mB N * β) ^ 2) (0 + uS) :=
      UB.mul u1 (ub_sq_mul2 (t : ℝ) β uB') (fun N _ => (G.nA N).1) (fun N _ => sq_nonneg _)
    rw [zero_add] at h1 h2
    refine ⟨u1, ?_, ?_⟩
    · exact ((UB.const_mul 2 (by norm_num) u2).add (UB.const_mul 2 (by norm_num) h1)).of_le fun N _ =>
        le_of_eq (by ring)
    · exact ((UB.const_mul 2 (by norm_num) u3).add (UB.const_mul 2 (by norm_num) h2)).of_le fun N _ =>
        le_of_eq (by ring)
  · obtain ⟨u1, u2, u3⟩ := G.uO
    have h1 : UB (fun N => gO N * (mF N * β) ^ 2) (0 + 0) :=
      UB.mul u1 (ub_sq_mul β uF') (fun N _ => (G.nO N).1) (fun N _ => sq_nonneg _)
    have h2 : UB (fun N => gO N * (t * mF N * β) ^ 2) (0 + 0) :=
      UB.mul u1 (ub_sq_mul2 (t : ℝ) β uF') (fun N _ => (G.nO N).1) (fun N _ => sq_nonneg _)
    rw [zero_add] at h1 h2
    refine ⟨u1, ?_, ?_⟩
    · exact ((UB.const_mul 2 (by norm_num) u2).add (UB.const_mul 2 (by norm_num) h1)).of_le fun N _ =>
        le_of_eq (by ring)
    · exact ((UB.const_mul 2 (by norm_num) u3).add (UB.const_mul 2 (by norm_num) h2)).of_le fun N _ =>
        le_of_eq (by ring)

end TensorEngine.Rules.TrainedDeep
