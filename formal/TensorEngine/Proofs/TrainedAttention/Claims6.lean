/- The per-op claims of W_o, the residual add, ln_f and the unembedding for `qAll` (see Claims5): the realisation's
   pointwise bounds on E integrated against the event. -/
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import TensorEngine.Proofs.TrainedAttention.Claims4
import TensorEngine.Proofs.TrainedAttention.Claims5

set_option linter.unusedSimpArgs false
set_option linter.deprecated false
set_option maxHeartbeats 4000000

open Finset MeasureTheory

namespace TensorEngine.Rules.TrainedAttn

open Exp Claims TensorEngine.Rules Ops

variable {A : Finset String} {r : String → ℝ} {p : Par} {V H D T : ℝ → ℕ} {ed hk : Exp}

theorem chq0' (q : ChangeQ) (N : ℝ) : chq q 0 N = q.2.1 N := rfl
theorem chq1' (q : ChangeQ) (N : ℝ) : chq q 1 N = q.2.2.1 N := rfl
theorem chq2' (q : ChangeQ) (N : ℝ) : chq q 2 N = q.2.2.2.1 N := rfl
theorem chq3' (q : ChangeQ) (N : ℝ) : chq q 3 N = q.2.2.2.2 N := rfl

theorem muQ_eq (qmu : ℝ → ℝ) (c : Fin 4) (N : ℝ) : muQ qmu c N = if c = 0 then qmu N else 0 := by
  fin_cases c <;> simp [muQ]

/-- The relative reading's algebra: 2 g min(4 b / xl, 4) q ≤ 8 (C / cx) g b when q ≤ C and cx ≤ xl. -/
theorem rel_algebra (g b qx C cx xl : ℝ) (hg : 0 ≤ g) (hb : 0 ≤ b) (hq0 : 0 ≤ qx) (hq : qx ≤ C) (hcx : 0 < cx)
    (hx : cx ≤ xl) : 2 * g * min (4 * b / xl) 4 * qx ≤ 8 * (C / cx) * (g * b) := by
  have hx0 : 0 < xl := lt_of_lt_of_le hcx hx
  have hC0 : 0 ≤ C := le_trans hq0 hq
  have hm : min (4 * b / xl) 4 ≤ 4 * b / xl := min_le_left _ _
  have h1 : 2 * g * min (4 * b / xl) 4 * qx ≤ 2 * g * (4 * b / xl) * C :=
    mul_le_mul (mul_le_mul_of_nonneg_left hm (by positivity)) hq hq0 (by positivity)
  have h2 : 2 * g * (4 * b / xl) * C ≤ 8 * (C / cx) * (g * b) := by
    have e1 : 2 * g * (4 * b / xl) * C = 8 * C * (g * b) / xl := by ring
    have e2 : 8 * (C / cx) * (g * b) = 8 * C * (g * b) / cx := by ring
    rw [e1, e2]
    exact div_le_div_of_nonneg_left (by positivity) hcx hx
  linarith

section Rand

variable {Ω : ℝ → Type} [∀ N, MeasureSpace (Ω N)] [∀ N, IsProbabilityMeasure (volume : Measure (Ω N))]
variable {net : ∀ N, Ω N → Inst (V N) (H N) (D N) (T N)} {E : ∀ N, Set (Ω N)} {β KS KZ KU : ℝ}

theorem tE_eq (f : ∀ N, Ω N → ℝ) (N : ℝ) : tE E f N = ∫ ω, (E N).indicator (f N) ω := rfl

theorem q10_nonnegQ (S : Scales A r p V H D T ed hk) (hβ : 0 ≤ β) (hKS : 0 < KS) (M0 M1 : ℝ) :
    NonnegQ (q10 A r p V H D T net E β KS M0 M1) := by
  have n9 := q9_nonnegQ (net := net) (E := E) S hβ hKS M0 M1
  refine ⟨fun N hN => ?_, fun c N hN => ?_⟩
  · have h9 := n9.1 N hN
    have hr0 : 0 ≤ rho (PS H D) (NW A r) N := le_trans zero_le_one (one_le_rho _ _ _)
    have hNW := (NW_pos (A := A) (r := r) N hN).le
    show 0 ≤ p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * (NW A r N * (q9 A r p V H D T net E β KS M0 M1).1 N)
    positivity
  · rw [chq_q10]
    exact tE_nonneg' (E := E) _ (fun N ω => meanSquare_nonneg _ _) N hN

theorem q11_nonnegQ (S : Scales A r p V H D T ed hk) (hβ : 0 ≤ β) (hKS : 0 < KS) (M0 M1 : ℝ) :
    NonnegQ (q11 A r p V H D T net E β KS M0 M1) := by
  have n1 := q1_nonnegQ (p := p) (V := V) (H := H) (D := D)
  have n10 := q10_nonnegQ (net := net) (E := E) S hβ hKS M0 M1
  refine ⟨fun N hN => ?_, fun c N hN => ?_⟩
  · have := n1.1 N hN
    have := n10.1 N hN
    show 0 ≤ 2 * ((q1 p V H D).1 N + (q10 A r p V H D T net E β KS M0 M1).1 N)
    positivity
  · rw [chq_q11]
    exact tE_nonneg' (E := E) _ (fun N ω => meanSquare_nonneg _ _) N hN

theorem q12_nonnegQ : NonnegQ (q12 p V H D T net E) := by
  refine ⟨fun N hN => ?_, fun c N hN => ?_⟩
  · exact sq_nonneg _
  · rw [chq_q12]
    exact tE_nonneg' (E := E) _ (fun N ω => meanSquare_nonneg _ _) N hN

/-! ### W_o -/

theorem wo_claims (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T ed hk)
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ)
    (hM0 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ hd s, |(net N ω).S hd s| ≤ M0)
    (hM1 : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N, ∀ c hd s, |(net N ω).dS c hd s| ≤ M1) :
    LinearInitClaims A r (q9 A r p V H D T net E β KS M0 M1) (q10 A r p V H D T net E β KS M0 M1)
      (Attn.width (-1/2)) (Attn.width (-1)) (Attn.width (-1)) one (Attn.width 1) (Attn.width (1/2))
      [Attn.width 1] := by
  obtain ⟨CS, hCS⟩ := rhoS_bound S
  have n9 := q9_nonnegQ (net := net) (E := E) S R.hβ R.hKS M0 M1
  have n10 := q10_nonnegQ (net := net) (E := E) S R.hβ R.hKS M0 M1
  have hGqn : UpperSum A r (fun N => (nd H D N : ℝ) ^ 2) [Attn.width 1] := upperSum_one (upper_size_sq S.sn)
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ rho (PS H D) (NW A r) N := fun N _ => le_trans zero_le_one (one_le_rho _ _ _)
  refine linear_claims_gen (k := p.ko) (s := p.sO) (a := p.aO) (g := p.gO) (nn := nd H D)
    (ρ := rho (PS H D) (NW A r)) (P := PS H D) (qx := q9 A r p V H D T net E β KS M0 M1)
    (qy := q10 A r p V H D T net E β KS M0 M1) (hk := S.ko) (hs := S.sO) (ha := S.aO) (hg := S.gO) (Cρ := CS)
    (hρ := hCS) (hP := upper_PS S) (hP0 := PS_nonneg) (hGq := hGqn)
    (hin := n9) (hy := n10.2) (hF := fun N _ => rfl) (h0 := ?_) (h1 := ?_) (h2 := ?_) (h3 := ?_)
  · intro N hN
    have hPS0 := PS_nonneg (H := H) (D := D) N hN
    have hρN := hρ0 N hN
    have h90 := n9.ch.1 N hN
    have key := tE_le1 (E N) (R.meas N) (fun ω => meanSquare (H N * D N) ((net N ω).dO 0))
      (fun ω => meanSquare (H N * D N) (net N ω).Z)
      (3 * ((nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.aO N ^ 2)))
      (3 * ((nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N * (p.aO N ^ 2 + p.gO N ^ 2)
        * (q9 A r p V H D T net E β KS M0 M1).2.1 N)))
      (by positivity) (by positivity) (fun ω => meanSquare_nonneg _ _) (R.iZ N) (fun ω hω => by
        obtain ⟨-, -, -, h, -, -, -⟩ := down_pointwise S R M0 M1 hM0 hM1 N hN ω hω
        rw [chq0'] at h
        linarith)
    calc (q10 A r p V H D T net E β KS M0 M1).2.1 N
        = ∫ ω, (E N).indicator (fun ω => meanSquare (H N * D N) ((net N ω).dO 0)) ω := rfl
      _ ≤ _ := key
      _ = _ := by
        show _ * (q9 A r p V H D T net E β KS M0 M1).1 N + _ = _
        ring
  · intro N hN
    have hPS0 := PS_nonneg (H := H) (D := D) N hN
    have hρN := hρ0 N hN
    have h91 := n9.ch.2.1 N hN
    have h90 := n9.ch.1 N hN
    have key := tE_le0 (E N) (R.meas N) (fun ω => meanSquare (H N * D N) ((net N ω).dO 1))
      (3 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * PS H D N * (q9 A r p V H D T net E β KS M0 M1).2.2.1 N
        + (nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N * (p.aO N ^ 2 + p.gO N ^ 2)
          * (q9 A r p V H D T net E β KS M0 M1).2.2.1 N)
        + p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * PS H D N * (q9 A r p V H D T net E β KS M0 M1).2.1 N))
      (by positivity) (fun ω => meanSquare_nonneg _ _) (fun ω hω => by
        obtain ⟨-, -, -, -, h, -, -⟩ := down_pointwise S R M0 M1 hM0 hM1 N hN ω hω
        rw [chq1', chq0'] at h
        exact h)
    exact key
  · intro N hN
    have hPS0 := PS_nonneg (H := H) (D := D) N hN
    have hρN := hρ0 N hN
    have h92 := n9.ch.2.2.1 N hN
    have h93 := n9.ch.2.2.2 N hN
    have key := tE_le0 (E N) (R.meas N) (fun ω => meanSquare (H N * D N) ((net N ω).dO 2))
      (3 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N * p.sO N ^ 2 * PS H D N * ((q9 A r p V H D T net E β KS M0 M1).2.2.2.1 N
        + (q9 A r p V H D T net E β KS M0 M1).2.2.2.2 N)))
      (by positivity) (fun ω => meanSquare_nonneg _ _) (fun ω hω => by
        obtain ⟨-, -, -, -, -, h, -⟩ := down_pointwise S R M0 M1 hM0 hM1 N hN ω hω
        rw [chq2', chq3'] at h
        exact h)
    exact key
  · intro N hN
    have hρN := hρ0 N hN
    have h92 := n9.ch.2.2.1 N hN
    have h93 := n9.ch.2.2.2 N hN
    have key := tE_le0 (E N) (R.meas N) (fun ω => meanSquare (H N * D N) ((net N ω).dO 3))
      (3 * ((nd H D N : ℝ) ^ 2 * (p.ko N ^ 2 * rho (PS H D) (NW A r) N * (p.aO N ^ 2 + p.gO N ^ 2)
          * ((q9 A r p V H D T net E β KS M0 M1).2.2.2.1 N + (q9 A r p V H D T net E β KS M0 M1).2.2.2.2 N))))
      (by positivity) (fun ω => meanSquare_nonneg _ _) (fun ω hω => by
        obtain ⟨-, -, -, -, -, -, h⟩ := down_pointwise S R M0 M1 hM0 hM1 N hN ω hω
        rw [chq2', chq3'] at h
        exact h)
    exact key

/-! ### the residual add -/

theorem res_claims (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T ed hk)
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ) :
    AddClaims A r (q1 p V H D) (q10 A r p V H D T net E β KS M0 M1) (q11 A r p V H D T net E β KS M0 M1) := by
  have n1 := q1_nonnegQ (p := p) (V := V) (H := H) (D := D)
  have n10 := q10_nonnegQ (net := net) (E := E) S R.hβ R.hKS M0 M1
  have n11 := q11_nonnegQ (net := net) (E := E) S R.hβ R.hKS M0 M1
  refine ⟨2, ⟨n1.1, n10.1⟩, fun c => ⟨n1.2 c, n10.2 c⟩, ⟨n11.ch.1, n11.ch.2.1, n11.ch.2.2.1, n11.ch.2.2.2⟩,
    fun N _ => le_of_eq rfl, fun c N hN => ?_⟩
  have hNW := NW_pos (A := A) (r := r) N hN
  have hb := n1.2 c N hN
  have key := tE_le1 (E N) (R.meas N) (fun ω => meanSquare (H N * D N) ((net N ω).dres c))
    (fun ω => meanSquare (H N * D N) ((net N ω).dO c)) 2 (2 * chq (q1 p V H D) c N) (by norm_num) (by positivity)
    (fun ω => meanSquare_nonneg _ _) (R.iO N c) (fun ω hω => by
      have hdh := ((prefix_chain A r p V H D T N hNW (net N ω) (R.cond N hN ω hω)).1 (net N ω).qr).2 c
      have h2 := ms_add2 (H N * D N) ((net N ω).dh c (net N ω).qr) ((net N ω).dO c)
      show meanSquare (H N * D N) (fun i => (net N ω).dh c (net N ω).qr i + (net N ω).dO c i) ≤ _
      linarith)
  rw [chq_q11, chq_q10]
  simp only [tE_eq] at key ⊢
  linarith

theorem res_lower (S : Scales A r p V H D T ed hk) (hβ : 0 ≤ β) (hKS : 0 < KS) (M0 M1 : ℝ) :
    ∃ c : ℝ, 0 < c ∧ ∀ N : ℝ, 1 ≤ N →
      c * (q1 p V H D).1 N ≤ (q11 A r p V H D T net E β KS M0 M1).1 N := by
  have n10 := q10_nonnegQ (net := net) (E := E) S hβ hKS M0 M1
  refine ⟨2, by norm_num, fun N hN => ?_⟩
  have := n10.1 N hN
  show 2 * (q1 p V H D).1 N ≤ 2 * ((q1 p V H D).1 N + (q10 A r p V H D T net E β KS M0 M1).1 N)
  linarith

/-! ### ln_f -/

theorem lnf_claims (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T ed hk)
    (R : RandHyps A r p V H D T net E β KS KZ KU) (M0 M1 : ℝ) :
    NormClaims A r (q11 A r p V H D T net E β KS M0 M1) (q12 p V H D T net E) one one := by
  obtain ⟨C0, hC0, hC⟩ := prefix_uppers hr S
  obtain ⟨C10, hC10⟩ := q10_fwd_le hr S R M0 M1
  obtain ⟨cx, hcx, hxl⟩ := lower_one_bound S.xlf
  have n11 := q11_nonnegQ (net := net) (E := E) S R.hβ R.hKS M0 M1
  have n12 := q12_nonnegQ (p := p) (V := V) (H := H) (D := D) (T := T) (net := net) (E := E)
  have hq11 : ∀ N : ℝ, 1 ≤ N → (q11 A r p V H D T net E β KS M0 M1).1 N ≤ 2 * (C0 + C10) := fun N hN => by
    show 2 * ((q1 p V H D).1 N + (q10 A r p V H D T net E β KS M0 M1).1 N) ≤ _
    linarith [(hC N hN).1, hC10 N hN]
  have hC10' : 0 ≤ C10 := by
    have := hC10 1 le_rfl
    have := (q10_nonnegQ (net := net) (E := E) S R.hβ R.hKS M0 M1).1 1 le_rfl
    linarith
  refine ⟨fun N => p.γf N ^ 2, fun N => 2 * p.aGf N ^ 2, fun c => relQ p.γf p.xlf (chq (q11 A r p V H D T net E β KS M0 M1) c),
    1, 8 * (2 * (C0 + C10) / cx), 8, S.γf, upper_cmul (by norm_num) S.aGf,
    ⟨nonneg_sq _, fun N _ => by positivity, fun c => ⟨fun N hN => ?_, n11.2 c⟩⟩,
    ⟨n12.ch.1, n12.ch.2.1, n12.ch.2.2⟩, fun N _ => by show p.γf N ^ 2 ≤ 1 * p.γf N ^ 2; rw [one_mul],
    fun c N hN => ?_, fun c N hN => ?_, fun c N hN => ?_⟩
  · have := lower_pos S.xl N hN
    have hx := lower_pos S.xlf N hN
    have hb := n11.2 c N hN
    unfold relQ
    exact mul_nonneg (by positivity) (le_min (by positivity) (by norm_num))
  · -- relative reading
    have hb := n11.2 c N hN
    have hx := hxl N hN
    have hq0 := n11.1 N hN
    unfold relQ
    have hC0' : 0 ≤ C0 := hC0
    exact rel_algebra (p.γf N ^ 2) _ _ _ cx _ (sq_nonneg _) hb hq0 (hq11 N hN) hcx hx
  · unfold relQ
    have hm : min (4 * chq (q11 A r p V H D T net E β KS M0 M1) c N / p.xlf N) 4 ≤ 4 := min_le_right _ _
    have hg := sq_nonneg (p.γf N)
    nlinarith
  · -- the change, integrated
    have hxl0 : 0 < p.xlf N := lower_pos S.xlf N hN
    have key := tE_le_min (E N) (R.meas N) (fun ω => meanSquare (H N * D N) ((net N ω).dy c))
      (fun ω => meanSquare (H N * D N) ((net N ω).dres c)) (2 * p.γf N ^ 2) (4 / p.xlf N) 4
      (if c = 0 then 2 * p.aGf N ^ 2 else 0) (by positivity) (by positivity) (by norm_num)
      (by split_ifs <;> positivity) (fun ω => meanSquare_nonneg _ _) (R.iR N c) (fun ω hω => by
        have hC' := R.cond N hN ω hω
        obtain ⟨-, h⟩ := norm_local (net N ω).epsf hC'.eps.2 (net N ω).Γf (net N ω).dΓf (net N ω).res
          (net N ω).dres (p.γf N) (p.aGf N) (p.xlf N) hC'.gain.2.2.1 hC'.gain.2.2.2 hC'.xpos.2 hC'.low.2
          hC'.postDivisor.2 (fun c => meanSquare (H N * D N) ((net N ω).dres c)) (fun c => le_rfl)
        have h' := h c
        have e : 4 * meanSquare (H N * D N) ((net N ω).dres c) / p.xlf N
            = 4 / p.xlf N * meanSquare (H N * D N) ((net N ω).dres c) := by ring
        rw [e] at h'
        exact h')
    rw [chq_q12, muQ_eq]
    simp only [tE_eq]
    have e2 : ∫ ω, (E N).indicator (fun ω => meanSquare (H N * D N) ((net N ω).dres c)) ω
        = chq (q11 A r p V H D T net E β KS M0 M1) c N := by
      rw [chq_q11]; rfl
    rw [e2] at key
    have e3 : 4 / p.xlf N * chq (q11 A r p V H D T net E β KS M0 M1) c N
        = 4 * chq (q11 A r p V H D T net E β KS M0 M1) c N / p.xlf N := by ring
    rw [e3] at key
    unfold relQ
    split_ifs at key ⊢ <;> simpa using key

/-! ### the unembedding -/

theorem rhoU_bound (S : Scales A r p V H D T ed hk) (KU : ℝ) (hKU : 0 ≤ KU) :
    ∃ Cρ, ∀ N : ℝ, 1 ≤ N → 1 ≤ rhoU A r H D KU N ∧ rhoU A r H D KU N ≤ Cρ := by
  obtain ⟨c, hc, hn⟩ := nd_le S
  refine ⟨max 1 (KU * c), fun N hN => ⟨le_max_left _ _, ?_⟩⟩
  unfold rhoU
  apply max_le_max le_rfl
  have hW := NW_pos (A := A) (r := r) N hN
  rw [div_le_iff₀ hW]
  calc KU * (nd H D N : ℝ) ≤ KU * (c * NW A r N) := mul_le_mul_of_nonneg_left (hn N hN) hKU
    _ = KU * c * NW A r N := by ring

theorem upper_PU (S : Scales A r p V H D T ed hk) : Upper A r (PU V H D) (Attn.width 1) := by
  have h := upper_cmul (q := fun N => (nd H D N : ℝ) ^ 2) (c := 128) (by norm_num) (upper_size_sq S.sn)
  refine upper_of_le h (fun N hN => ?_)
  have hn := size_one_le S.sn N hN
  have hV := size_one_le S.sV N hN
  unfold PU
  have h1 : (nd H D N : ℝ) ^ 2 / (V N : ℝ) ≤ (nd H D N : ℝ) ^ 2 := div_le_self (sq_nonneg _) hV
  nlinarith

theorem PU_nonneg : Nonneg (PU V H D) := fun N _ => by unfold PU; positivity

theorem unembed_claims (hr : ∀ a, 0 ≤ r a) (S : Scales A r p V H D T ed hk)
    (R : RandHyps A r p V H D T net E β KS KZ KU) :
    LinearInitClaims A r (q12 p V H D T net E) (q13 A r p V H D T net E KU) (Attn.width (-1)) (Attn.width (-1))
      (Attn.width (-1)) one (Attn.width 1) (Attn.width 1) [Attn.width 1] := by
  obtain ⟨CU, hCU⟩ := rhoU_bound S KU R.hKU
  have n12 := q12_nonnegQ (p := p) (V := V) (H := H) (D := D) (T := T) (net := net) (E := E)
  have hGqn : UpperSum A r (fun N => (nd H D N : ℝ) ^ 2) [Attn.width 1] := upperSum_one (upper_size_sq S.sn)
  have hρ0 : ∀ N : ℝ, 1 ≤ N → 0 ≤ rhoU A r H D KU N := fun N hN => le_trans zero_le_one (hCU N hN).1
  have nq13 : ∀ c, Nonneg (fun N => tE E (fun N ω => meanSquare (V N) ((net N ω).dlg c)) N) := fun c N hN =>
    tE_nonneg' (E := E) _ (fun N ω => meanSquare_nonneg _ _) N hN
  -- the pointwise bounds on E (linear op on the realisation's own changes)
  have pw : ∀ N : ℝ, 1 ≤ N → ∀ ω ∈ E N,
      meanSquare (V N) ((net N ω).dlg 0) ≤ 3 * ((nd H D N : ℝ) ^ 2 * (p.ku N ^ 2 * rhoU A r H D KU N * p.aU N ^ 2
        * p.γf N ^ 2) + (nd H D N : ℝ) ^ 2 * (p.ku N ^ 2 * rhoU A r H D KU N * (p.aU N ^ 2 + p.gU N ^ 2)
        * meanSquare (H N * D N) ((net N ω).dy 0))) ∧
      meanSquare (V N) ((net N ω).dlg 1) ≤ 3 * (p.ku N ^ 2 * rhoU A r H D KU N * p.sU N ^ 2 * PU V H D N
        * meanSquare (H N * D N) ((net N ω).dy 1)
        + (nd H D N : ℝ) ^ 2 * (p.ku N ^ 2 * rhoU A r H D KU N * (p.aU N ^ 2 + p.gU N ^ 2)
          * meanSquare (H N * D N) ((net N ω).dy 1))
        + p.ku N ^ 2 * rhoU A r H D KU N * p.sU N ^ 2 * PU V H D N * meanSquare (H N * D N) ((net N ω).dy 0)) ∧
      meanSquare (V N) ((net N ω).dlg 2) ≤ 3 * (p.ku N ^ 2 * rhoU A r H D KU N * p.sU N ^ 2 * PU V H D N
        * (meanSquare (H N * D N) ((net N ω).dy 2) + meanSquare (H N * D N) ((net N ω).dy 3))) ∧
      meanSquare (V N) ((net N ω).dlg 3) ≤ 3 * ((nd H D N : ℝ) ^ 2 * (p.ku N ^ 2 * rhoU A r H D KU N
        * (p.aU N ^ 2 + p.gU N ^ 2) * (meanSquare (H N * D N) ((net N ω).dy 2)
          + meanSquare (H N * D N) ((net N ω).dy 3)))) := by
    intro N hN ω hω
    have hC := R.cond N hN ω hω
    obtain ⟨hV, hH, hD⟩ := hC.pos
    have hn : 0 < H N * D N := Nat.mul_pos hH hD
    have hku : (net N ω).ku = p.ku N := hC.mult.2.2.2.2.2.1
    have hy := (norm_local (net N ω).epsf hC.eps.2 (net N ω).Γf (net N ω).dΓf (net N ω).res (net N ω).dres
      (p.γf N) (p.aGf N) (p.xlf N) hC.gain.2.2.1 hC.gain.2.2.2 hC.xpos.2 hC.low.2
      hC.postDivisor.2 (fun c => meanSquare (H N * D N) ((net N ω).dres c)) (fun c => le_rfl)).1
    have hρ := (hCU N hN).1
    have hPU : PU V H D N = 64 * (((H N * D N : ℕ) : ℝ) + ((H N * D N : ℕ) : ℝ) ^ 2 / (V N : ℝ)) := rfl
    have hρpos : 0 < rhoU A r H D KU N := by linarith
    obtain ⟨-, h2, h3, h4, h5⟩ := linQ_dominates hV hn (net N ω).ku (p.sU N) (p.aU N) (p.gU N) (net N ω).Wu (net N ω).Gu
      (net N ω).dWu hC.opU hC.eU.1 hC.eU.2 (net N ω).y (net N ω).dy (rhoU A r H D KU N) (PU V H D N)
      (PU V H D N / rhoU A r H D KU N) (p.γf N ^ 2) (fun c => meanSquare (H N * D N) ((net N ω).dy c)) hy
      (fun c => le_rfl) hPU hρ (by rw [mul_div_cancel₀ _ hρpos.ne'])
    rw [hku] at h2 h3 h4 h5
    refine ⟨?_, ?_, ?_, ?_⟩
    · show meanSquare (V N) (lchg (net N ω).ku (net N ω).Wu (net N ω).Gu (net N ω).dWu (net N ω).y (net N ω).dy 0) ≤ _
      rw [hku]; exact h2
    · show meanSquare (V N) (lchg (net N ω).ku (net N ω).Wu (net N ω).Gu (net N ω).dWu (net N ω).y (net N ω).dy 1) ≤ _
      rw [hku]; exact h3
    · show meanSquare (V N) (lchg (net N ω).ku (net N ω).Wu (net N ω).Gu (net N ω).dWu (net N ω).y (net N ω).dy 2) ≤ _
      rw [hku]; exact h4
    · show meanSquare (V N) (lchg (net N ω).ku (net N ω).Wu (net N ω).Gu (net N ω).dWu (net N ω).y (net N ω).dy 3) ≤ _
      rw [hku]; exact h5
  refine linear_claims_gen (k := p.ku) (s := p.sU) (a := p.aU) (g := p.gU) (nn := nd H D)
    (ρ := rhoU A r H D KU) (P := PU V H D) (qx := q12 p V H D T net E)
    (qy := q13 A r p V H D T net E KU) (hk := S.ku) (hs := S.sU) (ha := S.aU) (hg := S.gU) (Cρ := CU)
    (hρ := hCU) (hP := upper_PU S) (hP0 := PU_nonneg) (hGq := hGqn)
    (hin := n12) (hy := fun c => by fin_cases c <;> exact nq13 _) (hF := fun N _ => rfl) (h0 := ?_) (h1 := ?_) (h2 := ?_) (h3 := ?_)
  · intro N hN
    have hρN := hρ0 N hN
    have hY := (n12.ch.1 N hN)
    have key := tE_le1 (E N) (R.meas N) (fun ω => meanSquare (V N) ((net N ω).dlg 0))
      (fun ω => meanSquare (H N * D N) ((net N ω).dy 0))
      (3 * ((nd H D N : ℝ) ^ 2 * (p.ku N ^ 2 * rhoU A r H D KU N * (p.aU N ^ 2 + p.gU N ^ 2))))
      (3 * ((nd H D N : ℝ) ^ 2 * (p.ku N ^ 2 * rhoU A r H D KU N * p.aU N ^ 2 * p.γf N ^ 2)))
      (by positivity) (by positivity) (fun ω => meanSquare_nonneg _ _) (R.iY N 0) (fun ω hω => by
        have h := (pw N hN ω hω).1
        linarith)
    calc (q13 A r p V H D T net E KU).2.1 N
        = ∫ ω, (E N).indicator (fun ω => meanSquare (V N) ((net N ω).dlg 0)) ω := rfl
      _ ≤ _ := key
      _ = _ := by
        have e1 : (q12 p V H D T net E).1 N = p.γf N ^ 2 := rfl
        have e2 : (q12 p V H D T net E).2.1 N
            = ∫ ω, (E N).indicator (fun ω => meanSquare (H N * D N) ((net N ω).dy 0)) ω := rfl
        rw [e1, e2]; ring
  · intro N hN
    have hρN := hρ0 N hN
    have hP0 := PU_nonneg (V := V) (H := H) (D := D) N hN
    have key := tE_le2 (E N) (R.meas N) (fun ω => meanSquare (V N) ((net N ω).dlg 1))
      (fun ω => meanSquare (H N * D N) ((net N ω).dy 1)) (fun ω => meanSquare (H N * D N) ((net N ω).dy 0))
      (3 * (p.ku N ^ 2 * rhoU A r H D KU N * p.sU N ^ 2 * PU V H D N
        + (nd H D N : ℝ) ^ 2 * (p.ku N ^ 2 * rhoU A r H D KU N * (p.aU N ^ 2 + p.gU N ^ 2))))
      (3 * (p.ku N ^ 2 * rhoU A r H D KU N * p.sU N ^ 2 * PU V H D N)) 0
      (by positivity) (by positivity) le_rfl (fun ω => meanSquare_nonneg _ _) (R.iY N 1) (R.iY N 0)
      (fun ω hω => by
        have h := (pw N hN ω hω).2.1
        linarith)
    calc (q13 A r p V H D T net E KU).2.2.1 N
        = ∫ ω, (E N).indicator (fun ω => meanSquare (V N) ((net N ω).dlg 1)) ω := rfl
      _ ≤ _ := key
      _ = _ := by
        have e2 : (q12 p V H D T net E).2.2.1 N
            = ∫ ω, (E N).indicator (fun ω => meanSquare (H N * D N) ((net N ω).dy 1)) ω := rfl
        have e3 : (q12 p V H D T net E).2.1 N
            = ∫ ω, (E N).indicator (fun ω => meanSquare (H N * D N) ((net N ω).dy 0)) ω := rfl
        rw [e2, e3]; ring
  · intro N hN
    have hρN := hρ0 N hN
    have hP0 := PU_nonneg (V := V) (H := H) (D := D) N hN
    have key := tE_le2 (E N) (R.meas N) (fun ω => meanSquare (V N) ((net N ω).dlg 2))
      (fun ω => meanSquare (H N * D N) ((net N ω).dy 2)) (fun ω => meanSquare (H N * D N) ((net N ω).dy 3))
      (3 * (p.ku N ^ 2 * rhoU A r H D KU N * p.sU N ^ 2 * PU V H D N))
      (3 * (p.ku N ^ 2 * rhoU A r H D KU N * p.sU N ^ 2 * PU V H D N)) 0
      (by positivity) (by positivity) le_rfl (fun ω => meanSquare_nonneg _ _) (R.iY N 2) (R.iY N 3)
      (fun ω hω => by
        have h := (pw N hN ω hω).2.2.1
        linarith)
    calc (q13 A r p V H D T net E KU).2.2.2.1 N
        = ∫ ω, (E N).indicator (fun ω => meanSquare (V N) ((net N ω).dlg 2)) ω := rfl
      _ ≤ _ := key
      _ = _ := by
        have e2 : (q12 p V H D T net E).2.2.2.1 N
            = ∫ ω, (E N).indicator (fun ω => meanSquare (H N * D N) ((net N ω).dy 2)) ω := rfl
        have e3 : (q12 p V H D T net E).2.2.2.2 N
            = ∫ ω, (E N).indicator (fun ω => meanSquare (H N * D N) ((net N ω).dy 3)) ω := rfl
        rw [e2, e3]; ring
  · intro N hN
    have hρN := hρ0 N hN
    have key := tE_le2 (E N) (R.meas N) (fun ω => meanSquare (V N) ((net N ω).dlg 3))
      (fun ω => meanSquare (H N * D N) ((net N ω).dy 2)) (fun ω => meanSquare (H N * D N) ((net N ω).dy 3))
      (3 * ((nd H D N : ℝ) ^ 2 * (p.ku N ^ 2 * rhoU A r H D KU N * (p.aU N ^ 2 + p.gU N ^ 2))))
      (3 * ((nd H D N : ℝ) ^ 2 * (p.ku N ^ 2 * rhoU A r H D KU N * (p.aU N ^ 2 + p.gU N ^ 2)))) 0
      (by positivity) (by positivity) le_rfl (fun ω => meanSquare_nonneg _ _) (R.iY N 2) (R.iY N 3)
      (fun ω hω => by
        have h := (pw N hN ω hω).2.2.2
        linarith)
    calc (q13 A r p V H D T net E KU).2.2.2.2 N
        = ∫ ω, (E N).indicator (fun ω => meanSquare (V N) ((net N ω).dlg 3)) ω := rfl
      _ ≤ _ := key
      _ = _ := by
        have e2 : (q12 p V H D T net E).2.2.2.1 N
            = ∫ ω, (E N).indicator (fun ω => meanSquare (H N * D N) ((net N ω).dy 2)) ω := rfl
        have e3 : (q12 p V H D T net E).2.2.2.2 N
            = ∫ ω, (E N).indicator (fun ω => meanSquare (H N * D N) ((net N ω).dy 3)) ω := rfl
        rw [e2, e3]; ring

end Rand

end TensorEngine.Rules.TrainedAttn
