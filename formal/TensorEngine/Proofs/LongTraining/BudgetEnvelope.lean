/- Elementary upper envelopes for the row and rate certificate recursions. -/
import TensorEngine.Proofs.LongTraining.BudgetBounds

noncomputable section

namespace TensorEngine.RatesGen

/-- A simultaneous power envelope for all three regularity coefficients. -/
def QEnvelope (b : ℝ) (e : ℕ) (x : QC) : Prop :=
  0 ≤ x.L ∧ x ≤ ⟨b ^ e, e, e⟩

lemma QEnvelope.mono_exp {b : ℝ} {e f : ℕ} {x : QC}
    (hb : 1 ≤ b) (h : QEnvelope b e x) (hef : e ≤ f) : QEnvelope b f x := by
  exact ⟨h.1, h.2.1.trans (pow_le_pow_right₀ hb hef),
    h.2.2.1.trans hef, h.2.2.2.trans hef⟩

lemma QEnvelope.coord {b : ℝ} (hb : 1 ≤ b) : QEnvelope b 1 qCoord := by
  simpa [QEnvelope, QC.le_def, qCoord] using hb

lemma QEnvelope.par {b Θ : ℝ} (hΘ : 0 ≤ Θ) (hΘb : Θ + 1 ≤ b) :
    QEnvelope b 1 (qPar Θ) := by
  simp only [QEnvelope, QC.le_def, qPar, pow_one]
  exact ⟨by linarith, hΘb, by omega, by omega⟩

lemma QEnvelope.sup {b : ℝ} {e f : ℕ} {x y : QC} (hb : 1 ≤ b)
    (hx : QEnvelope b e x) (hy : QEnvelope b f y) :
    QEnvelope b (max e f) (qMax x y) := by
  have hx' := hx.mono_exp hb (le_max_left e f)
  have hy' := hy.mono_exp hb (le_max_right e f)
  exact ⟨hx.1.trans (le_max_left _ _), max_le hx'.2.1 hy'.2.1,
    max_le hx'.2.2.1 hy'.2.2.1, max_le hx'.2.2.2 hy'.2.2.2⟩

lemma QEnvelope.add {b : ℝ} {e f : ℕ} {x y : QC} (hb : 2 ≤ b)
    (hx : QEnvelope b e x) (hy : QEnvelope b f y) :
    QEnvelope b (max e f + 1) (qAdd x y) := by
  have hb1 : 1 ≤ b := by linarith
  have hx' := hx.mono_exp hb1 (le_max_left e f)
  have hy' := hy.mono_exp hb1 (le_max_right e f)
  refine ⟨add_nonneg hx.1 hy.1, ?_, ?_, ?_⟩
  · change x.L + y.L ≤ b ^ (max e f + 1)
    rw [pow_succ]
    nlinarith [pow_nonneg (by linarith : 0 ≤ b) (max e f), hx'.2.1, hy'.2.1]
  · exact (max_le hx'.2.2.1 hy'.2.2.1).trans (Nat.le_succ _)
  · exact (max_le hx'.2.2.2 hy'.2.2.2).trans (Nat.le_succ _)

lemma QEnvelope.mul {b : ℝ} {e f : ℕ} {x y : QC} (hb : 2 ≤ b)
    (hx : QEnvelope b e x) (hy : QEnvelope b f y) :
    QEnvelope b (e + f + 1) (qMul x y) := by
  refine ⟨mul_nonneg (mul_nonneg (by norm_num) hx.1) hy.1, ?_, ?_, ?_⟩
  · change 2 * x.L * y.L ≤ b ^ (e + f + 1)
    have hxy := mul_le_mul hx.2.1 hy.2.1 hy.1 (pow_nonneg (by linarith : 0 ≤ b) e)
    rw [← pow_add] at hxy
    rw [pow_succ]
    nlinarith [pow_nonneg (by linarith : 0 ≤ b) (e + f)]
  · change max (x.g + y.p) (y.g + x.p) ≤ e + f + 1
    have hxp : x.p ≤ e := hx.2.2.1
    have hxg : x.g ≤ e := hx.2.2.2
    have hyp : y.p ≤ f := hy.2.2.1
    have hyg : y.g ≤ f := hy.2.2.2
    omega
  · change x.g + y.g ≤ e + f + 1
    have hxg : x.g ≤ e := hx.2.2.2
    have hyg : y.g ≤ f := hy.2.2.2
    omega

lemma QEnvelope.sum {b : ℝ} {e m : ℕ} {x : QC} (hb : 1 ≤ b)
    (hm : (m : ℝ) ≤ b) (hx : QEnvelope b e x) :
    QEnvelope b (e + 1) (qSum m x) := by
  refine ⟨mul_nonneg (Nat.cast_nonneg m) hx.1, ?_,
    hx.2.2.1.trans (Nat.le_succ _), hx.2.2.2.trans (Nat.le_succ _)⟩
  change (m : ℝ) * x.L ≤ b ^ (e + 1)
  calc
    _ ≤ b * b ^ e := mul_le_mul hm hx.2.1 hx.1 (by linarith)
    _ = b ^ (e + 1) := by rw [pow_succ]; ring

lemma QEnvelope.comp {b : ℝ} {e f : ℕ} {c x : QC} (hb : 3 ≤ b)
    (hc : QEnvelope b e c) (hx : QEnvelope b f x) :
    QEnvelope b (e + (f + 1) * (e + 1)) (qCompQ c x) := by
  have hb1 : 1 ≤ b := by linarith
  have hc0 : 0 ≤ c.L := hc.1
  have hx0 : 0 ≤ x.L := hx.1
  have hp : 1 ≤ b ^ f := one_le_pow₀ hb1
  have hbas : 1 + 2 * x.L ≤ b ^ (f + 1) := by
    rw [pow_succ]
    nlinarith [hx.2.1]
  have hpow : (1 + 2 * x.L) ^ max (c.p + 1) c.g ≤ (b ^ (f + 1)) ^ (e + 1) := by
    have hdeg : max (c.p + 1) c.g ≤ e + 1 := by
      have hcp : c.p ≤ e := hc.2.2.1
      have hcg : c.g ≤ e := hc.2.2.2
      omega
    exact (pow_le_pow_left₀ (by linarith [hx.1]) hbas _).trans
      (pow_le_pow_right₀ (one_le_pow₀ hb1) hdeg)
  refine ⟨by change 0 ≤ c.L * (1 + 2 * x.L) ^ _; positivity, ?_, ?_, ?_⟩
  · change c.L * (1 + 2 * x.L) ^ _ ≤ _
    calc
      _ ≤ b ^ e * (b ^ (f + 1)) ^ (e + 1) :=
        mul_le_mul hc.2.1 hpow (by positivity) (by positivity)
      _ = b ^ (e + (f + 1) * (e + 1)) := by rw [← pow_mul, ← pow_add]
  · change x.g * c.p + x.p ≤ e + (f + 1) * (e + 1)
    have hm : x.g * c.p ≤ f * e := Nat.mul_le_mul hx.2.2.2 hc.2.2.1
    have hxp : x.p ≤ f := hx.2.2.1
    nlinarith
  · change x.g * c.g ≤ e + (f + 1) * (e + 1)
    have hm : x.g * c.g ≤ f * e := Nat.mul_le_mul hx.2.2.2 hc.2.2.2
    nlinarith

lemma qUpTo_const (c : QC) (k : ℕ) : qUpTo (fun _ => c) k = c := by
  induction k with
  | zero => rfl
  | succ k ih => simp [qUpTo, ih, qMax]

lemma upTo_const (r : ℝ) (k : ℕ) : upTo (fun _ => r) k = r := by
  induction k with
  | zero => rfl
  | succ k ih => simp [upTo, ih]

lemma qInp_one_const (c x : QC) (k : ℕ) :
    qInp (fun _ => 1) (fun _ => c) k x = qCompQ c x := by
  simp [qInp, upTo_const, qUpTo_const, qSmul]

lemma QEnvelope.rowA {b Θ : ℝ} {e k cm : ℕ} {x : QC}
    (hb : 3 ≤ b) (hΘ : 0 ≤ Θ) (hΘb : Θ + 1 ≤ b)
    (hk : (k : ℝ) ≤ b) (hx : QEnvelope b e x) :
    QEnvelope b (e + 4) (qRowA Θ cm k x) := by
  have hb1 : 1 ≤ b := by linarith
  have hb2 : 2 ≤ b := by linarith
  have hm : ((min k cm : ℕ) : ℝ) ≤ b :=
    le_trans (show ((min k cm : ℕ) : ℝ) ≤ (k : ℝ) by exact_mod_cast min_le_left k cm) hk
  have h := (QEnvelope.coord hb1).add hb2 (((QEnvelope.par hΘ hΘb).mul hb2 hx).sum hb1 hm)
  exact h.mono_exp hb1 (by omega)

lemma QEnvelope.rowGam {b Θ : ℝ} {e k cm : ℕ} {x : QC}
    (hb : 3 ≤ b) (hΘ : 0 ≤ Θ) (hΘb : Θ + 1 ≤ b)
    (hk : (k : ℝ) ≤ b) (hx : QEnvelope b e x) :
    QEnvelope b (e + 9) (qRowGam Θ cm k x) := by
  have hb1 : 1 ≤ b := by linarith
  have hb2 : 2 ≤ b := by linarith
  have hm : ((min k cm : ℕ) : ℝ) ≤ b :=
    le_trans (show ((min k cm : ℕ) : ℝ) ≤ (k : ℝ) by exact_mod_cast min_le_left k cm) hk
  have hp := QEnvelope.par hΘ hΘb
  have hA := hx.rowA hb hΘ hΘb hk (cm := cm)
  have h := hp.mul hb2 ((hp.mul hb2 hA).add hb2 ((hp.mul hb2 hx).sum hb1 hm))
  exact h.mono_exp hb1 (by omega)

lemma QEnvelope.newG {b Θ : ℝ} {e k cm : ℕ} {x : QC}
    (hb : 3 ≤ b) (hΘ : 0 ≤ Θ) (hΘb : Θ + 1 ≤ b)
    (hk : (k : ℝ) ≤ b) (hx : QEnvelope b e x) :
    QEnvelope b (e + 14) (qNewG Θ cm k x) := by
  have hb1 : 1 ≤ b := by linarith
  have hb2 : 2 ≤ b := by linarith
  have hm : ((min k cm : ℕ) : ℝ) ≤ b :=
    le_trans (show ((min k cm : ℕ) : ℝ) ≤ (k : ℝ) by exact_mod_cast min_le_left k cm) hk
  have hp := QEnvelope.par hΘ hΘb
  have hA := hx.rowA hb hΘ hΘb hk (cm := cm)
  have hG := hx.rowGam hb hΘ hΘb hk (cm := cm)
  have h := (((hp.mul hb2 hG).sum hb1 hm).add hb2 (hp.mul hb2 hA)).add hb2
    ((hp.mul hb2 hx).sum hb1 hm)
  exact h.mono_exp hb1 (by omega)

lemma QEnvelope.newD {b Θ : ℝ} {d e k cm : ℕ} {c x : QC}
    (hb : 3 ≤ b) (hΘ : 0 ≤ Θ) (hΘb : Θ + 1 ≤ b)
    (hk : (k : ℝ) ≤ b) (hc : QEnvelope b d c) (hx : QEnvelope b e x) :
    QEnvelope b (max (d + (e + 1) * (d + 1)) (e + 3) + 3)
      (qNewD (fun _ => 1) (fun _ => c) Θ cm k x) := by
  have hb1 : 1 ≤ b := by linarith
  have hb2 : 2 ≤ b := by linarith
  have hm : ((min k cm : ℕ) : ℝ) ≤ b :=
    le_trans (show ((min k cm : ℕ) : ℝ) ≤ (k : ℝ) by exact_mod_cast min_le_left k cm) hk
  have hp := QEnvelope.par hΘ hΘb
  have hi := hc.comp hb hx
  rw [← qInp_one_const c x k] at hi
  have h := hp.mul hb2 (hi.add hb2 ((hp.mul hb2 hx).sum hb1 hm))
  exact h.mono_exp hb1 (by omega)

/-- A closed, elementary bound for the complete stage-k row certificate, with
constant input regularity and unit Gaussian scales. -/
theorem qSt_power_envelope {b Θ : ℝ} {d K : ℕ} {c : QC}
    (hb : 3 ≤ b) (hΘ : 0 ≤ Θ) (hΘb : Θ + 1 ≤ b)
    (hK : (K : ℝ) ≤ b) (hc : QEnvelope b d c) (cm : ℕ) :
    ∀ k ≤ K, QEnvelope b ((100 * (d + 1)) ^ (k + 1))
      (qSt (fun _ => 1) (fun _ => c) Θ cm k) := by
  intro k hk
  induction k with
  | zero =>
      refine ⟨le_rfl, ?_, Nat.zero_le _, Nat.zero_le _⟩
      change 0 ≤ b ^ _
      positivity
  | succ k ih =>
      have hb1 : 1 ≤ b := by linarith
      have hkK : k ≤ K := by omega
      have ih := ih hkK
      have hk' : (k : ℝ) ≤ b := le_trans (show (k : ℝ) ≤ K by exact_mod_cast hkK) hK
      let e := (100 * (d + 1)) ^ (k + 1)
      have he : 1 ≤ e := one_le_pow₀ (by omega : 1 ≤ 100 * (d + 1))
      have hG := ih.newG hb hΘ hΘb hk' (cm := cm)
      have hD := QEnvelope.newD hb hΘ hΘb hk' hc ih (cm := cm)
      have h := ih.sup hb1 (hG.sup hb1 hD)
      apply h.mono_exp hb1
      rw [pow_succ]
      change max e (max (e + 14) (max (d + (e + 1) * (d + 1)) (e + 3) + 3)) ≤ e * (100 * (d + 1))
      simp only [max_le_iff]
      constructor
      · nlinarith
      · constructor
        · nlinarith
        · have hed : d ≤ e * d := by nlinarith
          have h1 : d + (e + 1) * (d + 1) + 3 ≤ e * (100 * (d + 1)) := by nlinarith
          have h2 : e + 6 ≤ e * (100 * (d + 1)) := by nlinarith
          omega

#print axioms qSt_power_envelope

def integrandEnvelopeExp (d K : ℕ) : ℕ := (100 * (d + 1)) ^ (K + 3)

/-- One closed power envelope bounds every integrand used by the parameter recursion. -/
theorem qIntegrands_power_envelope {b Θ : ℝ} {d K : ℕ} {cφ cψ : QC}
    (hb : 3 ≤ b) (hΘ : 0 ≤ Θ) (hΘb : Θ + 1 ≤ b)
    (hK : (K : ℝ) ≤ b) (hcφ : QEnvelope b d cφ) (hcψ : QEnvelope b d cψ) (cm : ℕ)
    {k : ℕ} (hk : k ≤ K) :
    QEnvelope b (integrandEnvelopeExp d K) (qGram (fun _ => 1) (fun _ => cφ) Θ cm k) ∧
    QEnvelope b (integrandEnvelopeExp d K)
      (qRes (fun _ => 1) (fun _ => cφ) Θ cm k (qSt (fun _ => 1) (fun _ => cφ) Θ cm k)) ∧
    QEnvelope b (integrandEnvelopeExp d K) (qZd (fun _ => 1) (fun _ => cφ) Θ cm k) ∧
    QEnvelope b (integrandEnvelopeExp d K) (qHs (fun _ => 1) (fun _ => cφ) Θ cm k) ∧
    QEnvelope b (integrandEnvelopeExp d K) (qMom (fun _ => 1) (fun _ => cφ) Θ cm (fun _ => cψ) k) := by
  have hb1 : 1 ≤ b := by linarith
  have hb2 : 2 ≤ b := by linarith
  have hk' : (k : ℝ) ≤ b := le_trans (show (k : ℝ) ≤ K by exact_mod_cast hk) hK
  have hm : ((min k cm : ℕ) : ℝ) ≤ b :=
    le_trans (show ((min k cm : ℕ) : ℝ) ≤ (k : ℝ) by exact_mod_cast min_le_left k cm) hk'
  let e := (100 * (d + 1)) ^ (K + 1)
  have he : 1 ≤ e := one_le_pow₀ (by omega : 1 ≤ 100 * (d + 1))
  have hF : integrandEnvelopeExp d K = e * (100 * (d + 1)) ^ 2 := by
    dsimp [integrandEnvelopeExp, e]
    rw [show K + 3 = (K + 1) + 2 by omega, pow_add]
  have hsmall : e * (100 * (d + 1)) ≤ e * (100 * (d + 1)) ^ 2 :=
    Nat.mul_le_mul_left e (by nlinarith)
  have hed : d ≤ e * d := by nlinarith
  have hS : QEnvelope b e (qSt (fun _ => 1) (fun _ => cφ) Θ cm k) :=
    (qSt_power_envelope hb hΘ hΘb hK hcφ cm k hk).mono_exp hb1
      (pow_le_pow_right₀ (by omega : 1 ≤ 100 * (d + 1)) (by omega))
  have hI := hcφ.comp hb hS
  rw [← qInp_one_const cφ _ k] at hI
  have hA := hS.rowA hb hΘ hΘb hk' (cm := cm)
  have hpar := QEnvelope.par hΘ hΘb
  have hG := hI.mul hb2 hI
  have hR := hI.add hb2 ((hpar.mul hb2 hS).sum hb1 hm)
  have hZ := (hA.mul hb2 hI).sup hb1 (hA.mul hb2 hS)
  have hH := hS.mul hb2 (QEnvelope.coord hb1)
  have hM := hcψ.comp hb hS
  refine ⟨hG.mono_exp hb1 ?_, hR.mono_exp hb1 ?_, hZ.mono_exp hb1 ?_,
    hH.mono_exp hb1 ?_, hM.mono_exp hb1 ?_⟩
  all_goals rw [hF]
  · nlinarith [hsmall]
  · have h1 : d + (e + 1) * (d + 1) + 1 ≤ e * (100 * (d + 1)) ^ 2 := by nlinarith [hsmall]
    have h2 : e + 4 ≤ e * (100 * (d + 1)) ^ 2 := by nlinarith [hsmall]
    omega
  · simp only [max_le_iff]
    constructor <;> nlinarith [hsmall]
  · nlinarith [hsmall]
  · nlinarith [hsmall]

#print axioms qIntegrands_power_envelope

lemma QEnvelope.iBd {b : ℝ} {d k K : ℕ} {c : QC} (hb : 1 ≤ b)
    (hc : QEnvelope b d c) (hk : k ≤ K) (hgm : gm K d ≤ b) :
    0 ≤ iBd k c ∧ iBd k c ≤ b ^ (d + 1) := by
  have hg : gm k c.g ≤ b := ((gm_mono_left c.g hk).trans
    (gm_mono_right K hc.2.2.2)).trans hgm
  refine ⟨mul_nonneg hc.1 (gm_nonneg _ _), ?_⟩
  calc
    _ ≤ b ^ d * b := mul_le_mul hc.2.1 hg (gm_nonneg _ _) (pow_nonneg (by linarith) _)
    _ = b ^ (d + 1) := (pow_succ _ _).symm

lemma sqrt_le_power {b x : ℝ} {e : ℕ} (hb : 1 ≤ b) (hx0 : 0 ≤ x) (hx : x ≤ b ^ e) :
    Real.sqrt x ≤ b ^ e := by
  have hp : 1 ≤ b ^ e := one_le_pow₀ hb
  have hs := Real.sq_sqrt hx0
  have hs0 := Real.sqrt_nonneg x
  nlinarith

/-- Polynomial dependence on the preceding parameter bound leads to an elementary,
closed upper bound on the complete `thBd` recursion. The base controls the inverse
pivot floor and one explicit Gaussian moment; no unknown recursion occurs on the RHS. -/
theorem thBd_upper_of_integrands {b lam : ℝ} {F K cm : ℕ} {cφ cψ : ℝ → QC}
    (hb : 3 ≤ b) (hK : (K : ℝ) ≤ b) (hcm : (cm : ℝ) ≤ b)
    (hlam : lam⁻¹ ≤ b) (hgm : gm K F ≤ b)
    (hgram : ∀ Θ, 0 ≤ Θ → ∀ k ≤ K, QEnvelope (b * (Θ + 1)) F
      (qGram (fun _ => 1) (fun _ => cφ Θ) Θ cm k))
    (hzd : ∀ Θ, 0 ≤ Θ → ∀ k ≤ K, QEnvelope (b * (Θ + 1)) F
      (qZd (fun _ => 1) (fun _ => cφ Θ) Θ cm k))
    (hmom : ∀ Θ, 0 ≤ Θ → ∀ k ≤ K, QEnvelope (b * (Θ + 1)) F
      (qMom (fun _ => 1) (fun _ => cφ Θ) Θ cm (fun _ => cψ Θ) k)) :
    thBd (fun _ => 1) (fun Θ _ => cφ Θ) (fun Θ _ => cψ Θ) lam cm K + 1 ≤
      b ^ ((4 * F + 10) ^ (K + 1)) := by
  have hb1 : 1 ≤ b := by linarith
  let D := 4 * F + 10
  have hD : 1 ≤ D := by dsimp [D]; omega
  have hmain : ∀ k ≤ K,
      thBd (fun _ => 1) (fun Θ _ => cφ Θ) (fun Θ _ => cψ Θ) lam cm k + 1 ≤
        b ^ (D ^ (k + 1)) := by
    intro k hk
    induction k with
    | zero => simpa [thBd] using (one_le_pow₀ hb1 : 1 ≤ b ^ (D ^ (0 + 1)))
    | succ k ih =>
      have hkK : k ≤ K := by omega
      have ih := ih hkK
      let X := thBd (fun _ => 1) (fun Θ _ => cφ Θ) (fun Θ _ => cψ Θ) lam cm k
      have hX : 0 ≤ X := thBd_nonneg _ _ _ _ _ _
      let B := b * (X + 1)
      have hbB : b ≤ B := by dsimp [B]; nlinarith
      have hB : 3 ≤ B := hb.trans hbB
      have hB1 : 1 ≤ B := by linarith
      have hXB : X + 1 ≤ B := by dsimp [B]; nlinarith
      have hG := (hgram X hX k hkK).iBd hB1 hkK (hgm.trans hbB)
      have hZ := (hzd X hX k hkK).iBd hB1 hkK (hgm.trans hbB)
      have hM := (hmom X hX k hkK).iBd hB1 hkK (hgm.trans hbB)
      have hS := sqrt_le_power hB1 hG.1 hG.2
      have hp : 1 ≤ B ^ (F + 1) := one_le_pow₀ hB1
      have hprod : (cm : ℝ) * Real.sqrt (iBd k (qGram (fun _ => 1) (fun _ => cφ X) X cm k))
          ≤ B ^ (F + 2) := by
        calc
          _ ≤ B * B ^ (F + 1) := mul_le_mul (hcm.trans hbB) hS (Real.sqrt_nonneg _) (by linarith)
          _ = B ^ (F + 2) := by rw [show F + 2 = (F + 1) + 1 by omega, pow_succ]; ring
      have hprod' : 1 + (cm : ℝ) * Real.sqrt (iBd k (qGram (fun _ => 1) (fun _ => cφ X) X cm k))
          ≤ B ^ (F + 3) := by
        have hp' : 1 ≤ B ^ (F + 2) := one_le_pow₀ hB1
        rw [show F + 3 = (F + 2) + 1 by omega, pow_succ]
        nlinarith
      have hZprod : iBd k (qZd (fun _ => 1) (fun _ => cφ X) X cm k) *
          (1 + (cm : ℝ) * Real.sqrt (iBd k (qGram (fun _ => 1) (fun _ => cφ X) X cm k)))
          ≤ B ^ (2 * F + 4) := by
        calc
          _ ≤ B ^ (F + 1) * B ^ (F + 3) := mul_le_mul hZ.2 hprod' (by positivity) (by positivity)
          _ = B ^ (2 * F + 4) := by rw [← pow_add]; congr 1 <;> omega
      have htop : thBd (fun _ => 1) (fun Θ _ => cφ Θ) (fun Θ _ => cψ Θ) lam cm (k + 1)
          ≤ B ^ (2 * F + 4) := by
        change max X (max lam⁻¹ (max _ (max _ _))) ≤ _
        refine max_le ?_ (max_le ?_ (max_le ?_ (max_le hZprod ?_)))
        · exact (by linarith : X ≤ B).trans (le_self_pow₀ hB1 (by omega))
        · exact (hlam.trans hbB).trans (le_self_pow₀ hB1 (by omega))
        · exact hS.trans (pow_le_pow_right₀ hB1 (by omega))
        · exact hM.2.trans (pow_le_pow_right₀ hB1 (by omega))
      have htop' : thBd (fun _ => 1) (fun Θ _ => cφ Θ) (fun Θ _ => cψ Θ) lam cm (k + 1) + 1
          ≤ B ^ (2 * F + 5) := by
        have hp' : 1 ≤ B ^ (2 * F + 4) := one_le_pow₀ hB1
        rw [show 2 * F + 5 = (2 * F + 4) + 1 by omega, pow_succ]
        nlinarith
      have hBB : B ≤ b ^ (D ^ (k + 1) + 1) := by
        calc
          _ ≤ b * b ^ (D ^ (k + 1)) := mul_le_mul_of_nonneg_left ih (by linarith)
          _ = b ^ (D ^ (k + 1) + 1) := by rw [pow_succ]; ring
      refine htop'.trans ((pow_le_pow_left₀ (by linarith) hBB _).trans ?_)
      rw [← pow_mul]
      apply pow_le_pow_right₀ hb1
      let e := D ^ (k + 1)
      have he : 1 ≤ e := one_le_pow₀ hD
      calc
        _ ≤ e * D := by
          change (e + 1) * (2 * F + 5) ≤ e * (4 * F + 10)
          nlinarith
        _ = D ^ (k + 1 + 1) := (pow_succ _ _).symm
  exact hmain K le_rfl


theorem thBd_power_envelope {b lam : ℝ} {d K cm : ℕ} {cφ cψ : ℝ → QC}
    (hb : 3 ≤ b) (hK : (K : ℝ) ≤ b) (hcm : (cm : ℝ) ≤ b)
    (hlam : lam⁻¹ ≤ b) (hgm : gm K (integrandEnvelopeExp d K) ≤ b)
    (hcφ : ∀ Θ, 0 ≤ Θ → QEnvelope (b * (Θ + 1)) d (cφ Θ))
    (hcψ : ∀ Θ, 0 ≤ Θ → QEnvelope (b * (Θ + 1)) d (cψ Θ)) :
    thBd (fun _ => 1) (fun Θ _ => cφ Θ) (fun Θ _ => cψ Θ) lam cm K + 1 ≤
      b ^ ((4 * integrandEnvelopeExp d K + 10) ^ (K + 1)) := by
  have hcaps : ∀ (Θ : ℝ), 0 ≤ Θ → ∀ k ≤ K, _ := fun Θ hΘ k hk =>
    qIntegrands_power_envelope (b := b * (Θ + 1)) (by nlinarith) hΘ (by nlinarith)
      (hK.trans (by nlinarith)) (hcφ Θ hΘ) (hcψ Θ hΘ) cm hk
  exact thBd_upper_of_integrands hb hK hcm hlam hgm
    (fun Θ hΘ k hk => (hcaps Θ hΘ k hk).1)
    (fun Θ hΘ k hk => (hcaps Θ hΘ k hk).2.2.1)
    (fun Θ hΘ k hk => (hcaps Θ hΘ k hk).2.2.2.2)

#print axioms thBd_upper_of_integrands
#print axioms thBd_power_envelope

end TensorEngine.RatesGen
