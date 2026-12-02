/- The quantities of the trained attention block along a ray, and the prefix of its realisation bounded by them.

   `Par`: the deterministic parameters at each width N: the multipliers, the init scales s (the operator-norm constant of
   an init matrix is 64 s²), the entry bounds of each matrix's step (a) and grown part (g) (for Adam:
   a = ηm·adamCSMax and g = t·ηm·adamCSMax, by `abs_adamDir_le_cs`), the gains' base bound γ and step bound,
   and the lower bounds xl, xlf of the two norms' inputs at the base point.

   `Cond p N I`: the deterministic conditions a realisation I satisfies on the trained theorems' event (operator norms of
   the init matrices, entry bounds of the steps and grown parts, gain bounds, the norms' inputs bounded below, the query
   row attending every key). Nothing about how the training history depends on the init weights.

   The prefix quantities (tokens, embed, ln, W_q, W_k, W_v) are explicit functions of `Par` and the sizes in the shapes of
   the rule model's per-op claims; `prefix_chain` bounds the realisation's mean squares by them, at every position. -/
import TensorEngine.Proofs.RuleCheck.ChannelBridgeBasic
import TensorEngine.Proofs.TrainedAttention.Local
import TensorEngine.Rules.ExamplesBasic

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

/-- The deterministic parameters along the ray. -/
structure Par where
  ke : ℝ → ℝ
  kq : ℝ → ℝ
  kk : ℝ → ℝ
  kv : ℝ → ℝ
  ko : ℝ → ℝ
  ku : ℝ → ℝ
  κ : ℝ → ℝ
  sE : ℝ → ℝ
  sQ : ℝ → ℝ
  sK : ℝ → ℝ
  sV : ℝ → ℝ
  sO : ℝ → ℝ
  sU : ℝ → ℝ
  aE : ℝ → ℝ
  aQ : ℝ → ℝ
  aK : ℝ → ℝ
  aV : ℝ → ℝ
  aO : ℝ → ℝ
  aU : ℝ → ℝ
  gE : ℝ → ℝ
  gQ : ℝ → ℝ
  gK : ℝ → ℝ
  gV : ℝ → ℝ
  gO : ℝ → ℝ
  gU : ℝ → ℝ
  aG : ℝ → ℝ
  aGf : ℝ → ℝ
  γ : ℝ → ℝ
  γf : ℝ → ℝ
  xl : ℝ → ℝ
  xlf : ℝ → ℝ

/-- The deterministic conditions on one realisation (at width N), which the trained theorems require on their event. -/
structure Cond (p : Par) (N : ℝ) {V H D T : ℕ} (I : Inst V H D T) : Prop where
  pos : 0 < V ∧ 0 < H ∧ 0 < D
  mult : I.ke = p.ke N ∧ I.kq = p.kq N ∧ I.kk = p.kk N ∧ I.kv = p.kv N ∧ I.ko = p.ko N ∧ I.ku = p.ku N ∧
    I.κ = p.κ N
  opE : OpB (H * D) V (64 * p.sE N ^ 2) I.We
  opQ : OpB (H * D) (H * D) (64 * p.sQ N ^ 2) I.Wq
  opK : OpB (H * D) (H * D) (64 * p.sK N ^ 2) I.Wk
  opV : OpB (H * D) (H * D) (64 * p.sV N ^ 2) I.Wv
  opO : OpB (H * D) (H * D) (64 * p.sO N ^ 2) I.Wo
  opU : OpB V (H * D) (64 * p.sU N ^ 2) I.Wu
  eE : (∀ i j, |I.dWe i j| ≤ p.aE N) ∧ ∀ i j, |I.Ge i j| ≤ p.gE N
  eQ : (∀ i j, |I.dWq i j| ≤ p.aQ N) ∧ ∀ i j, |I.Gq i j| ≤ p.gQ N
  eK : (∀ i j, |I.dWk i j| ≤ p.aK N) ∧ ∀ i j, |I.Gk i j| ≤ p.gK N
  eV : (∀ i j, |I.dWv i j| ≤ p.aV N) ∧ ∀ i j, |I.Gv i j| ≤ p.gV N
  eO : (∀ i j, |I.dWo i j| ≤ p.aO N) ∧ ∀ i j, |I.Go i j| ≤ p.gO N
  eU : (∀ i j, |I.dWu i j| ≤ p.aU N) ∧ ∀ i j, |I.Gu i j| ≤ p.gU N
  gain : (∀ i, |I.Γ i| ≤ p.γ N) ∧ (∀ i, |I.dΓ i| ≤ p.aG N) ∧ (∀ i, |I.Γf i| ≤ p.γf N) ∧ (∀ i, |I.dΓf i| ≤ p.aGf N)
  eps : 0 ≤ I.eps ∧ 0 ≤ I.epsf
  postDivisor : (∀ s c, 0 < meanSquare (H * D) (fun i => I.h s i + I.dh c s i) + I.eps) ∧
    ∀ c, 0 < meanSquare (H * D) (fun i => I.res i + I.dres c i) + I.epsf
  low : (∀ s, p.xl N ≤ meanSquare (H * D) (I.h s)) ∧ p.xlf N ≤ meanSquare (H * D) I.res
  xpos : 0 < p.xl N ∧ 0 < p.xlf N
  last : ∀ k, k ≤ I.qr

/-! ### the quantities -/

/-- d_model = H·D. -/
def nd (H D : ℝ → ℕ) : ℝ → ℕ := fun N => H N * D N

/-- The forward factor of a linear op: max(1, P / N^fi) (so k² s² P ≤ k² ρ s² N^fi). -/
noncomputable def rho (P Nfi : ℝ → ℝ) : ℝ → ℝ := fun N => max 1 (P N / Nfi N)

/-- The quantities of a linear op, in the shape of `LinearInitClaims` (K = 3) with kk = k² ρ, s2 = s², the update gain
    nn², qmu = a², qG = a² + g², the propagation gain P, the fan-in count Nfi. -/
noncomputable def linQ (k s a g : ℝ → ℝ) (nn : ℝ → ℕ) (ρ P Nfi : ℝ → ℝ) (qin : ChangeQ) : ChangeQ :=
  (fun N => k N ^ 2 * ρ N * s N ^ 2 * (Nfi N * qin.1 N),
   fun N => 3 * ((nn N : ℝ) ^ 2 * (k N ^ 2 * ρ N * a N ^ 2 * qin.1 N)
     + (nn N : ℝ) ^ 2 * (k N ^ 2 * ρ N * (a N ^ 2 + g N ^ 2) * qin.2.1 N)),
   fun N => 3 * (k N ^ 2 * ρ N * s N ^ 2 * P N * qin.2.2.1 N
     + (nn N : ℝ) ^ 2 * (k N ^ 2 * ρ N * (a N ^ 2 + g N ^ 2) * qin.2.2.1 N)
     + k N ^ 2 * ρ N * s N ^ 2 * P N * qin.2.1 N),
   fun N => 3 * (k N ^ 2 * ρ N * s N ^ 2 * P N * (qin.2.2.2.1 N + qin.2.2.2.2 N)),
   fun N => 3 * ((nn N : ℝ) ^ 2 * (k N ^ 2 * ρ N * (a N ^ 2 + g N ^ 2) * (qin.2.2.2.1 N + qin.2.2.2.2 N))))

/-- The norm's relative-or-saturated change: 2 γ² min(4 b / xl, 4). -/
noncomputable def relQ (γ xl b : ℝ → ℝ) : ℝ → ℝ := fun N => 2 * γ N ^ 2 * min (4 * b N / xl N) 4

section Defs

variable (A : Finset String) (r : String → ℝ) (p : Par) (V H D : ℝ → ℕ)

/-- tokens: the one-hot input (mean square 1/V), no change. -/
noncomputable def q0 : ChangeQ := (fun N => 1 / (V N : ℝ), fun _ => 0, fun _ => 0, fun _ => 0, fun _ => 0)

/-- The spectral gain count of the embedding (V → d_model) and of a square d_model × d_model matrix. -/
noncomputable def PE : ℝ → ℝ := fun N => 64 * ((V N : ℝ) + (V N : ℝ) ^ 2 / (nd H D N : ℝ))
noncomputable def PS : ℝ → ℝ := fun N => 64 * ((nd H D N : ℝ) + (nd H D N : ℝ) ^ 2 / (nd H D N : ℝ))

/-- N^(val width), the width count of the ray. -/
noncomputable def NW : ℝ → ℝ := fun N => N ^ val A r (Attn.width 1)

noncomputable def q1 : ChangeQ :=
  linQ p.ke p.sE p.aE p.gE V (rho (PE V H D) (fun _ => 1)) (PE V H D) (fun _ => 1) (q0 V)

noncomputable def q2 : ChangeQ :=
  (fun N => p.γ N ^ 2, fun N => relQ p.γ p.xl (q1 p V H D).2.1 N + 2 * p.aG N ^ 2,
   relQ p.γ p.xl (q1 p V H D).2.2.1, relQ p.γ p.xl (q1 p V H D).2.2.2.1, relQ p.γ p.xl (q1 p V H D).2.2.2.2)

noncomputable def q3 : ChangeQ :=
  linQ p.kq p.sQ p.aQ p.gQ (nd H D) (rho (PS H D) (NW A r)) (PS H D) (NW A r) (q2 p V H D)
noncomputable def q4 : ChangeQ :=
  linQ p.kk p.sK p.aK p.gK (nd H D) (rho (PS H D) (NW A r)) (PS H D) (NW A r) (q2 p V H D)
noncomputable def q5 : ChangeQ :=
  linQ p.kv p.sV p.aV p.gV (nd H D) (rho (PS H D) (NW A r)) (PS H D) (NW A r) (q2 p V H D)

end Defs

/-! ### the realisation's prefix, bounded -/

theorem ms_onehot {V : ℕ} (t : Fin V) : meanSquare V (onehot t) = 1 / V := by
  rw [meanSquare_eq]
  congr 1
  rw [Finset.sum_eq_single t]
  · simp [onehot]
  · intro j _ hj; simp [onehot, hj]
  · simp

theorem P_le_rho (P Nfi : ℝ → ℝ) (N : ℝ) (hN : 0 < Nfi N) : P N ≤ rho P Nfi N * Nfi N := by
  unfold rho
  rw [← div_le_iff₀ hN]
  exact le_max_right _ _

theorem one_le_rho (P Nfi : ℝ → ℝ) (N : ℝ) : 1 ≤ rho P Nfi N := le_max_left _ _

/-- The linear op's real bounds are below `linQ`'s quantities (k² spec ≤ k² ρ s² N^fi, k² ≤ k² ρ). -/
theorem linQ_dominates {m nn : ℕ} (hm : 0 < m) (hnn : 0 < nn) (k s a g : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ)
    (hW0 : OpB m nn (64 * s ^ 2) W0) (hΔ : ∀ i j, |ΔW i j| ≤ a) (hG : ∀ i j, |G i j| ≤ g)
    (x : Fin nn → ℝ) (dx : Fin 4 → Fin nn → ℝ) (ρ P Nf X : ℝ) (B : Fin 4 → ℝ) (hX : meanSquare nn x ≤ X)
    (hB : ∀ c, meanSquare nn (dx c) ≤ B c) (hP : P = 64 * ((nn : ℝ) + (nn : ℝ) ^ 2 / m)) (hρ1 : 1 ≤ ρ)
    (hρ : P ≤ ρ * Nf) :
    meanSquare m (linear k W0 x) ≤ k ^ 2 * ρ * s ^ 2 * (Nf * X) ∧
    meanSquare m (lchg k W0 G ΔW x dx 0) ≤ 3 * ((nn : ℝ) ^ 2 * (k ^ 2 * ρ * a ^ 2 * X)
      + (nn : ℝ) ^ 2 * (k ^ 2 * ρ * (a ^ 2 + g ^ 2) * B 0)) ∧
    meanSquare m (lchg k W0 G ΔW x dx 1) ≤ 3 * (k ^ 2 * ρ * s ^ 2 * P * B 1
      + (nn : ℝ) ^ 2 * (k ^ 2 * ρ * (a ^ 2 + g ^ 2) * B 1) + k ^ 2 * ρ * s ^ 2 * P * B 0) ∧
    meanSquare m (lchg k W0 G ΔW x dx 2) ≤ 3 * (k ^ 2 * ρ * s ^ 2 * P * (B 2 + B 3)) ∧
    meanSquare m (lchg k W0 G ΔW x dx 3) ≤ 3 * ((nn : ℝ) ^ 2 * (k ^ 2 * ρ * (a ^ 2 + g ^ 2) * (B 2 + B 3))) := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := linear_local hm hnn k s a g W0 G ΔW hW0 hΔ hG x dx X B hX hB
  have hX0 : 0 ≤ X := le_trans (meanSquare_nonneg _ _) hX
  have hB0 : ∀ c, 0 ≤ B c := fun c => le_trans (meanSquare_nonneg _ _) (hB c)
  have hk2 := sq_nonneg k
  have hs2 := sq_nonneg s
  have hspec : spec s m nn = s ^ 2 * P := by unfold spec; rw [hP]; ring
  have hkk : k ^ 2 ≤ k ^ 2 * ρ := le_mul_of_one_le_right hk2 hρ1
  have hP0 : 0 ≤ P := by rw [hP]; positivity
  have hag : 0 ≤ a ^ 2 + g ^ 2 := by positivity
  have hn2 : (0 : ℝ) ≤ (nn : ℝ) ^ 2 := sq_nonneg _
  have hsP : k ^ 2 * spec s m nn ≤ k ^ 2 * ρ * s ^ 2 * P := by
    rw [hspec]; nlinarith [mul_le_mul_of_nonneg_right hkk (mul_nonneg hs2 hP0)]
  have hρ0 : 0 ≤ ρ := by linarith
  have hka : ∀ u : ℝ, 0 ≤ u → (nn : ℝ) ^ 2 * k ^ 2 * u ≤ (nn : ℝ) ^ 2 * (k ^ 2 * ρ * u) := fun u hu => by
    have := mul_le_mul_of_nonneg_right hkk hu
    nlinarith [mul_le_mul_of_nonneg_left this hn2]
  have hsB : ∀ u : ℝ, 0 ≤ u → k ^ 2 * spec s m nn * u ≤ k ^ 2 * ρ * s ^ 2 * P * u := fun u hu =>
    mul_le_mul_of_nonneg_right hsP hu
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · refine h1.trans ?_
    rw [hspec]
    have : s ^ 2 * P ≤ s ^ 2 * (ρ * Nf) := mul_le_mul_of_nonneg_left hρ hs2
    have h5 : k ^ 2 * (s ^ 2 * P) * X ≤ k ^ 2 * (s ^ 2 * (ρ * Nf)) * X :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left this hk2) hX0
    calc k ^ 2 * (s ^ 2 * P) * X ≤ k ^ 2 * (s ^ 2 * (ρ * Nf)) * X := h5
      _ = k ^ 2 * ρ * s ^ 2 * (Nf * X) := by ring
  · refine h2.trans ?_
    have e1 := hka (a ^ 2 * X) (by positivity)
    have e2 := hka ((a ^ 2 + g ^ 2) * B 0) (by have := hB0 0; positivity)
    have e3 : (nn : ℝ) ^ 2 * k ^ 2 * a ^ 2 * X + (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * B 0
        ≤ (nn : ℝ) ^ 2 * (k ^ 2 * ρ * a ^ 2 * X) + (nn : ℝ) ^ 2 * (k ^ 2 * ρ * (a ^ 2 + g ^ 2) * B 0) := by
      have r1 : (nn : ℝ) ^ 2 * k ^ 2 * a ^ 2 * X = (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 * X) := by ring
      have r2 : (nn : ℝ) ^ 2 * (k ^ 2 * ρ * a ^ 2 * X) = (nn : ℝ) ^ 2 * (k ^ 2 * ρ * (a ^ 2 * X)) := by ring
      have r3 : (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * B 0 = (nn : ℝ) ^ 2 * k ^ 2 * ((a ^ 2 + g ^ 2) * B 0) := by
        ring
      have r4 : (nn : ℝ) ^ 2 * (k ^ 2 * ρ * (a ^ 2 + g ^ 2) * B 0)
          = (nn : ℝ) ^ 2 * (k ^ 2 * ρ * ((a ^ 2 + g ^ 2) * B 0)) := by ring
      rw [r1, r2, r3, r4]; linarith
    linarith
  · refine h3.trans ?_
    have e1 := hsB (B 1) (hB0 1)
    have e2 := hsB (B 0) (hB0 0)
    have e3 := hka ((a ^ 2 + g ^ 2) * B 1) (by have := hB0 1; positivity)
    have r3 : (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * B 1 = (nn : ℝ) ^ 2 * k ^ 2 * ((a ^ 2 + g ^ 2) * B 1) := by
      ring
    have r4 : (nn : ℝ) ^ 2 * (k ^ 2 * ρ * (a ^ 2 + g ^ 2) * B 1)
        = (nn : ℝ) ^ 2 * (k ^ 2 * ρ * ((a ^ 2 + g ^ 2) * B 1)) := by ring
    rw [r3, r4] at *
    linarith
  · refine h4.trans ?_
    have e1 := hsB (B 2 + B 3) (add_nonneg (hB0 2) (hB0 3))
    linarith
  · refine h5.trans ?_
    have e3 := hka ((a ^ 2 + g ^ 2) * (B 2 + B 3)) (by have := hB0 2; have := hB0 3; positivity)
    have r3 : (nn : ℝ) ^ 2 * k ^ 2 * (a ^ 2 + g ^ 2) * (B 2 + B 3)
        = (nn : ℝ) ^ 2 * k ^ 2 * ((a ^ 2 + g ^ 2) * (B 2 + B 3)) := by ring
    have r4 : (nn : ℝ) ^ 2 * (k ^ 2 * ρ * (a ^ 2 + g ^ 2) * (B 2 + B 3))
        = (nn : ℝ) ^ 2 * (k ^ 2 * ρ * ((a ^ 2 + g ^ 2) * (B 2 + B 3))) := by ring
    rw [r3, r4]
    linarith

end TensorEngine.Rules.TrainedAttn

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

section Chain

variable (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ)

theorem chq0 (q : ChangeQ) : chq q 0 = q.2.1 := rfl
theorem chq1 (q : ChangeQ) : chq q 1 = q.2.2.1 := rfl
theorem chq2 (q : ChangeQ) : chq q 2 = q.2.2.2.1 := rfl
theorem chq3 (q : ChangeQ) : chq q 3 = q.2.2.2.2 := rfl

/-- A bound on all four channels from bounds on each. -/
theorem all_ch {f : Fin 4 → ℝ} {q : ChangeQ} {N : ℝ} (h0 : f 0 ≤ q.2.1 N) (h1 : f 1 ≤ q.2.2.1 N)
    (h2 : f 2 ≤ q.2.2.2.1 N) (h3 : f 3 ≤ q.2.2.2.2 N) : ∀ c, f c ≤ chq q c N := by
  intro c; fin_cases c
  · exact h0
  · exact h1
  · exact h2
  · exact h3

/-- A linear op of a realisation bounded by `linQ` in all channels. -/
theorem linQ_chain {m nn : ℕ} (hm : 0 < m) (hnn : 0 < nn) (k s a g : ℝ) (W0 G ΔW : Fin m → Fin nn → ℝ)
    (hW0 : OpB m nn (64 * s ^ 2) W0) (hΔ : ∀ i j, |ΔW i j| ≤ a) (hG : ∀ i j, |G i j| ≤ g)
    (x : Fin nn → ℝ) (dx : Fin 4 → Fin nn → ℝ) (kf sf af gf ρf Pf Nf : ℝ → ℝ) (nnf : ℝ → ℕ) (qin : ChangeQ) (N : ℝ)
    (hk : k = kf N) (hs : s = sf N) (ha : a = af N) (hg : g = gf N) (hnnf : nnf N = nn)
    (hX : meanSquare nn x ≤ qin.1 N) (hB : ∀ c, meanSquare nn (dx c) ≤ chq qin c N)
    (hP : Pf N = 64 * ((nn : ℝ) + (nn : ℝ) ^ 2 / m)) (hρ1 : 1 ≤ ρf N) (hρ : Pf N ≤ ρf N * Nf N) :
    meanSquare m (linear k W0 x) ≤ (linQ kf sf af gf nnf ρf Pf Nf qin).1 N ∧
    ∀ c, meanSquare m (lchg k W0 G ΔW x dx c) ≤ chq (linQ kf sf af gf nnf ρf Pf Nf qin) c N := by
  subst hk hs ha hg
  obtain ⟨h1, h2, h3, h4, h5⟩ := linQ_dominates hm hnn (kf N) (sf N) (af N) (gf N) W0 G ΔW hW0 hΔ hG x dx (ρf N) (Pf N)
    (Nf N) (qin.1 N) (fun c => chq qin c N) hX hB hP hρ1 hρ
  refine ⟨h1, all_ch (f := fun c => meanSquare m (lchg (kf N) W0 G ΔW x dx c)) ?_ ?_ ?_ ?_⟩
  · show _ ≤ 3 * ((nnf N : ℝ) ^ 2 * _ + _); rw [hnnf]; exact h2
  · show _ ≤ 3 * (_ + (nnf N : ℝ) ^ 2 * _ + _); rw [hnnf]; exact h3
  · exact h4
  · show _ ≤ 3 * ((nnf N : ℝ) ^ 2 * _); rw [hnnf]; exact h5

end Chain

end TensorEngine.Rules.TrainedAttn
