/- The per-op claims of the rule model (ConcreteAttn.lean's `LinearInitClaims`, `NormClaims`, ...) for the trained
   attention block's quantities (`qAll`): the prefix (tokens, embed, ln, W_q, W_k, W_v) from the parameters' scales. -/
import TensorEngine.Proofs.RuleCheck.Concrete
import TensorEngine.Proofs.TrainedAttention.Quant
import TensorEngine.Proofs.TrainedAttention.Upk

set_option linter.unusedSimpArgs false
set_option linter.deprecated false

open Finset

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ}

/-- The scales of the parameters and sizes along the ray (the engine's derived scales of `Attn.ops` / `AttnHd.ops`):
    the head dimension D has exponent `ed`, the score multiplier κ has exponent `hk`, with val hk + val ed ≤ 0 (the
    contraction's multiplier times its count bounded: true for both graphs). -/
structure Scales (A : Finset String) (r : String → ℝ) (p : Par) (V H D T : ℝ → ℕ) (ed hk : Exp) : Prop where
  sV : SizeTheta A r V one
  sD : SizeTheta A r D ed
  sn : SizeTheta A r (nd H D) (Attn.width 1)
  sT : SizeTheta A r T (Attn.seq 1)
  ke : Upper A r (fun N => p.ke N ^ 2) one
  keL : Lower A r (fun N => p.ke N ^ 2) one
  sE : Upper A r (fun N => p.sE N ^ 2) one
  sEL : Lower A r (fun N => p.sE N ^ 2) one
  aE : Upper A r (fun N => p.aE N ^ 2) one
  gE : Upper A r (fun N => p.gE N ^ 2) one
  kq : Upper A r (fun N => p.kq N ^ 2) one
  kk : Upper A r (fun N => p.kk N ^ 2) one
  kv : Upper A r (fun N => p.kv N ^ 2) one
  ko : Upper A r (fun N => p.ko N ^ 2) one
  ku : Upper A r (fun N => p.ku N ^ 2) one
  sQ : Upper A r (fun N => p.sQ N ^ 2) (Attn.width (-1/2))
  sK : Upper A r (fun N => p.sK N ^ 2) (Attn.width (-1/2))
  sV' : Upper A r (fun N => p.sV N ^ 2) (Attn.width (-1/2))
  sO : Upper A r (fun N => p.sO N ^ 2) (Attn.width (-1/2))
  sU : Upper A r (fun N => p.sU N ^ 2) (Attn.width (-1))
  aQ : Upper A r (fun N => p.aQ N ^ 2) (Attn.width (-1))
  aK : Upper A r (fun N => p.aK N ^ 2) (Attn.width (-1))
  aV : Upper A r (fun N => p.aV N ^ 2) (Attn.width (-1))
  aO : Upper A r (fun N => p.aO N ^ 2) (Attn.width (-1))
  aU : Upper A r (fun N => p.aU N ^ 2) (Attn.width (-1))
  gQ : Upper A r (fun N => p.gQ N ^ 2) (Attn.width (-1))
  gK : Upper A r (fun N => p.gK N ^ 2) (Attn.width (-1))
  gV : Upper A r (fun N => p.gV N ^ 2) (Attn.width (-1))
  gO : Upper A r (fun N => p.gO N ^ 2) (Attn.width (-1))
  gU : Upper A r (fun N => p.gU N ^ 2) (Attn.width (-1))
  γ : Upper A r (fun N => p.γ N ^ 2) one
  aG : Upper A r (fun N => p.aG N ^ 2) one
  γf : Upper A r (fun N => p.γf N ^ 2) one
  aGf : Upper A r (fun N => p.aGf N ^ 2) one
  κ : Upper A r (fun N => p.κ N ^ 2) hk
  xl : Lower A r p.xl one
  xlf : Lower A r p.xlf one
  κD : val A r hk + val A r ed ≤ 0

/-- **A linear op's quantities `linQ` satisfy `LinearInitClaims`** given the parameters' scales. -/
theorem linQ_claims (k s a g : ℝ → ℝ) (nn : ℝ → ℕ) (ρ P : ℝ → ℝ) (qin : ChangeQ) (σ μ kx fi pg : Exp)
    (gs : List Exp) (hk : Upper A r (fun N => k N ^ 2) kx) (hs : Upper A r (fun N => s N ^ 2) σ)
    (ha : Upper A r (fun N => a N ^ 2) μ) (hg : Upper A r (fun N => g N ^ 2) μ) (Cρ : ℝ)
    (hρ : ∀ N : ℝ, 1 ≤ N → 1 ≤ ρ N ∧ ρ N ≤ Cρ) (hP : Upper A r P pg) (hP0 : Nonneg P)
    (hGq : UpperSum A r (fun N => (nn N : ℝ) ^ 2) gs)
    (hin : Nonneg qin.1 ∧ Nonneg qin.2.1 ∧ Nonneg qin.2.2.1 ∧ Nonneg qin.2.2.2.1 ∧ Nonneg qin.2.2.2.2) :
    LinearInitClaims A r qin (linQ k s a g nn ρ P (fun N => N ^ val A r fi) qin) σ μ μ kx fi pg gs := by
  obtain ⟨n1, n2, n3, n4, n5⟩ := hin
  have hkk : Upper A r (fun N => k N ^ 2 * ρ N) kx := by
    have := upper_fmul (q := fun N => k N ^ 2) (ρ := ρ) (c := Cρ) (fun N hN => ⟨by linarith [(hρ N hN).1],
      (hρ N hN).2⟩) (fun N _ => sq_nonneg _) hk
    exact upper_of_le this (fun N hN => le_of_eq (by ring))
  have nkk : Nonneg (fun N => k N ^ 2 * ρ N) := fun N hN => mul_nonneg (sq_nonneg _) (by linarith [(hρ N hN).1])
  have nqG : Nonneg (fun N => a N ^ 2 + g N ^ 2) := fun N _ => by positivity
  refine ⟨fun N => s N ^ 2, fun N => k N ^ 2 * ρ N, fun N => N ^ val A r fi, fun N => a N ^ 2,
    fun N => a N ^ 2 + g N ^ 2, P, fun N => (nn N : ℝ) ^ 2, 3, hs, hkk, fun N _ => rfl, ha, upper_add ha hg, hP, hGq,
    ⟨nonneg_sq s, nkk, nonneg_sq a, nqG, hP0, fun N _ => sq_nonneg _⟩,
    ⟨n1, fun c => by fin_cases c <;> assumption⟩, fun c => ?_, fun N _ => by simp only [linQ], fun N _ => le_refl _,
    fun N _ => le_refl _, fun N _ => le_refl _, fun N _ => le_refl _⟩
  fin_cases c
  · intro N hN
    have := n1 N hN; have := n2 N hN; have := nkk N hN; have := nqG N hN
    simp only [chq, linQ]; positivity
  · intro N hN
    have := n2 N hN; have := n3 N hN; have := nkk N hN; have := nqG N hN; have := hP0 N hN
    simp only [chq, linQ]; positivity
  · intro N hN
    have := n4 N hN; have := n5 N hN; have := nkk N hN; have := hP0 N hN
    simp only [chq, linQ]; positivity
  · intro N hN
    have := n4 N hN; have := n5 N hN; have := nkk N hN; have := nqG N hN
    simp only [chq, linQ]; positivity

end TensorEngine.Rules.TrainedAttn

namespace TensorEngine.Rules.TrainedAttn

open Exp TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ}

section Prefix

variable {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}

/-- The quantities of a linear op are nonnegative. -/
theorem linQ_nonneg (k s a g : ℝ → ℝ) (nn : ℝ → ℕ) (ρ P Nfi : ℝ → ℝ) (qin : ChangeQ) (N : ℝ) (hρ : 0 ≤ ρ N)
    (hP : 0 ≤ P N) (hNf : 0 ≤ Nfi N) (h1 : 0 ≤ qin.1 N) (h2 : 0 ≤ qin.2.1 N) (h3 : 0 ≤ qin.2.2.1 N)
    (h4 : 0 ≤ qin.2.2.2.1 N) (h5 : 0 ≤ qin.2.2.2.2 N) :
    0 ≤ (linQ k s a g nn ρ P Nfi qin).1 N ∧ 0 ≤ (linQ k s a g nn ρ P Nfi qin).2.1 N ∧
    0 ≤ (linQ k s a g nn ρ P Nfi qin).2.2.1 N ∧ 0 ≤ (linQ k s a g nn ρ P Nfi qin).2.2.2.1 N ∧
    0 ≤ (linQ k s a g nn ρ P Nfi qin).2.2.2.2 N := by
  have hk := sq_nonneg (k N)
  have hs := sq_nonneg (s N)
  have ha := sq_nonneg (a N)
  have hag : 0 ≤ a N ^ 2 + g N ^ 2 := by positivity
  have hn := sq_nonneg (nn N : ℝ)
  have hkr : 0 ≤ k N ^ 2 * ρ N := mul_nonneg hk hρ
  have hkrs : 0 ≤ k N ^ 2 * ρ N * s N ^ 2 := mul_nonneg hkr hs
  have hkrsP : 0 ≤ k N ^ 2 * ρ N * s N ^ 2 * P N := mul_nonneg hkrs hP
  have hkrg : 0 ≤ k N ^ 2 * ρ N * (a N ^ 2 + g N ^ 2) := mul_nonneg hkr hag
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp only [linQ]
  · exact mul_nonneg hkrs (mul_nonneg hNf h1)
  · exact mul_nonneg (by norm_num) (add_nonneg (mul_nonneg hn (mul_nonneg (mul_nonneg hkr ha) h1))
      (mul_nonneg hn (mul_nonneg hkrg h2)))
  · exact mul_nonneg (by norm_num) (add_nonneg (add_nonneg (mul_nonneg hkrsP h3) (mul_nonneg hn (mul_nonneg hkrg h3)))
      (mul_nonneg hkrsP h2))
  · exact mul_nonneg (by norm_num) (mul_nonneg hkrsP (add_nonneg h4 h5))
  · exact mul_nonneg (by norm_num) (mul_nonneg hn (mul_nonneg hkrg (add_nonneg h4 h5)))

theorem size_one_le {n : ℝ → ℕ} {e : Exp} (h : SizeTheta A r n e) : ∀ N : ℝ, 1 ≤ N → (1 : ℝ) ≤ n N := by
  intro N hN
  have hpos := h.pos N hN
  have : 0 < n N := by exact_mod_cast hpos
  exact_mod_cast this

/-- The width count and the d_model count compare: n ≤ c2 N^w. -/
theorem nd_le (S : Scales A r p V H D T ed hk) : ∃ c, 0 < c ∧ ∀ N : ℝ, 1 ≤ N → (nd H D N : ℝ) ≤ c * NW A r N :=
  size_le S.sn

theorem NW_pos (N : ℝ) (hN : 1 ≤ N) : 0 < NW A r N := Real.rpow_pos_of_pos (by linarith) _

theorem PS_le (N : ℝ) (hn : (1 : ℝ) ≤ nd H D N) : PS H D N ≤ 128 * nd H D N := by
  unfold PS
  have h0 : (0 : ℝ) < nd H D N := by linarith
  have : (nd H D N : ℝ) ^ 2 / (nd H D N : ℝ) = nd H D N := by field_simp
  rw [this]; linarith

theorem rhoS_bound (S : Scales A r p V H D T ed hk) :
    ∃ Cρ, ∀ N : ℝ, 1 ≤ N → 1 ≤ rho (PS H D) (NW A r) N ∧ rho (PS H D) (NW A r) N ≤ Cρ := by
  obtain ⟨c, hc, hn⟩ := nd_le S
  refine ⟨max 1 (128 * c), fun N hN => ⟨one_le_rho _ _ _, ?_⟩⟩
  unfold rho
  apply max_le_max le_rfl
  have hW := NW_pos (A := A) (r := r) N hN
  rw [div_le_iff₀ hW]
  calc PS H D N ≤ 128 * nd H D N := PS_le N (size_one_le S.sn N hN)
    _ ≤ 128 * (c * NW A r N) := by linarith [hn N hN]
    _ = 128 * c * NW A r N := by ring

theorem upper_PS (S : Scales A r p V H D T ed hk) : Upper A r (PS H D) (Attn.width (1/2)) := by
  obtain ⟨c, hc, hn⟩ := nd_le S
  refine ⟨128 * c, fun N hN => ?_⟩
  have h1 := PS_le (H := H) (D := D) N (size_one_le S.sn N hN)
  have e : 2 * val A r (Attn.width (1/2)) = val A r (Attn.width 1) := by rw [val_width]; push_cast; ring
  rw [e]
  have := hn N hN
  unfold NW at this
  nlinarith

theorem PS_nonneg : Nonneg (PS H D) := fun N _ => by unfold PS; positivity

theorem q2_nonneg (S : Scales A r p V H D T ed hk) :
    Nonneg (q2 p V H D).1 ∧ Nonneg (q2 p V H D).2.1 ∧ Nonneg (q2 p V H D).2.2.1 ∧ Nonneg (q2 p V H D).2.2.2.1 ∧
      Nonneg (q2 p V H D).2.2.2.2 := by
  have hrel : ∀ b : ℝ → ℝ, Nonneg b → Nonneg (relQ p.γ p.xl b) := fun b hb N hN => by
    have := lower_pos S.xl N hN
    have := hb N hN
    unfold relQ; exact mul_nonneg (by positivity) (le_min (by positivity) (by norm_num))
  have n0 : Nonneg (q0 V).1 ∧ Nonneg (q0 V).2.1 ∧ Nonneg (q0 V).2.2.1 ∧ Nonneg (q0 V).2.2.2.1 ∧
      Nonneg (q0 V).2.2.2.2 :=
    ⟨fun N _ => by simp [q0], fun N _ => le_rfl, fun N _ => le_rfl, fun N _ => le_rfl, fun N _ => le_rfl⟩
  have n1 : Nonneg (q1 p V H D).2.1 ∧ Nonneg (q1 p V H D).2.2.1 ∧ Nonneg (q1 p V H D).2.2.2.1 ∧
      Nonneg (q1 p V H D).2.2.2.2 := by
    have h := fun N (hN : 1 ≤ N) => linQ_nonneg p.ke p.sE p.aE p.gE V (rho (PE V H D) (fun _ => 1)) (PE V H D)
      (fun _ => 1) (q0 V) N (le_trans zero_le_one (one_le_rho _ _ _)) (by unfold PE; positivity) zero_le_one
      (n0.1 N hN) (n0.2.1 N hN) (n0.2.2.1 N hN) (n0.2.2.2.1 N hN) (n0.2.2.2.2 N hN)
    exact ⟨fun N hN => (h N hN).2.1, fun N hN => (h N hN).2.2.1, fun N hN => (h N hN).2.2.2.1,
      fun N hN => (h N hN).2.2.2.2⟩
  exact ⟨fun N _ => sq_nonneg _, fun N hN => by
      have := hrel _ n1.1 N hN; simp only [q2]; positivity,
    hrel _ n1.2.1, hrel _ n1.2.2.1, hrel _ n1.2.2.2⟩

end Prefix

end TensorEngine.Rules.TrainedAttn
