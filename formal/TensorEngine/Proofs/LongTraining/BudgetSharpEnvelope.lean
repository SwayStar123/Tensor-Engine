/- Separate coefficient size from polynomial degree in the training certificate. -/
import TensorEngine.Proofs.LongTraining.BudgetEnvelope

noncomputable section

namespace TensorEngine.RatesGen

lemma QEnvelope.comp_degree {b : ℝ} {e f P : ℕ} {c x : QC} (hb : 3 ≤ b)
    (hc : QEnvelope b e c) (hcp : c.p ≤ P) (hcg : c.g ≤ P + 1)
    (hx : QEnvelope b f x) :
    QEnvelope b (e + (f + 1) * (P + 1)) (qCompQ c x) := by
  have hb1 : 1 ≤ b := by linarith
  have hc0 : 0 ≤ c.L := hc.1
  have hx0 : 0 ≤ x.L := hx.1
  have hp : 1 ≤ b ^ f := one_le_pow₀ hb1
  have hbas : 1 + 2 * x.L ≤ b ^ (f + 1) := by
    rw [pow_succ]
    nlinarith [hx.2.1]
  have hpow : (1 + 2 * x.L) ^ max (c.p + 1) c.g ≤ (b ^ (f + 1)) ^ (P + 1) := by
    have hdeg : max (c.p + 1) c.g ≤ P + 1 := by
      omega
    exact (pow_le_pow_left₀ (by linarith [hx.1]) hbas _).trans
      (pow_le_pow_right₀ (one_le_pow₀ hb1) hdeg)
  refine ⟨by change 0 ≤ c.L * (1 + 2 * x.L) ^ _; positivity, ?_, ?_, ?_⟩
  · change c.L * (1 + 2 * x.L) ^ _ ≤ _
    calc
      _ ≤ b ^ e * (b ^ (f + 1)) ^ (P + 1) :=
        mul_le_mul hc.2.1 hpow (by positivity) (by positivity)
      _ = b ^ (e + (f + 1) * (P + 1)) := by rw [← pow_mul, ← pow_add]
  · change x.g * c.p + x.p ≤ e + (f + 1) * (P + 1)
    have hm : x.g * c.p ≤ f * P := Nat.mul_le_mul hx.2.2.2 hcp
    have hxp : x.p ≤ f := hx.2.2.1
    nlinarith
  · change x.g * c.g ≤ e + (f + 1) * (P + 1)
    have hm : x.g * c.g ≤ f * (P + 1) := Nat.mul_le_mul hx.2.2.2 hcg
    nlinarith

lemma QEnvelope.newD_degree {b Θ : ℝ} {d e k cm P : ℕ} {c x : QC}
    (hb : 3 ≤ b) (hΘ : 0 ≤ Θ) (hΘb : Θ + 1 ≤ b)
    (hk : (k : ℝ) ≤ b) (hc : QEnvelope b d c) (hcp : c.p ≤ P) (hcg : c.g ≤ P + 1)
    (hx : QEnvelope b e x) :
    QEnvelope b (max (d + (e + 1) * (P + 1)) (e + 3) + 3)
      (qNewD (fun _ => 1) (fun _ => c) Θ cm k x) := by
  have hb1 : 1 ≤ b := by linarith
  have hb2 : 2 ≤ b := by linarith
  have hm : ((min k cm : ℕ) : ℝ) ≤ b :=
    le_trans (show ((min k cm : ℕ) : ℝ) ≤ (k : ℝ) by exact_mod_cast min_le_left k cm) hk
  have hp := QEnvelope.par hΘ hΘb
  have hi := hc.comp_degree hb hcp hcg hx
  rw [← qInp_one_const c x k] at hi
  have h := hp.mul hb2 (hi.add hb2 ((hp.mul hb2 hx).sum hb1 hm))
  exact h.mono_exp hb1 (by omega)

theorem qSt_sharp_power_envelope {b Θ : ℝ} {d P K : ℕ} {c : QC}
    (hb : 3 ≤ b) (hΘ : 0 ≤ Θ) (hΘb : Θ + 1 ≤ b)
    (hK : (K : ℝ) ≤ b) (hc : QEnvelope b d c) (hcp : c.p ≤ P) (hcg : c.g ≤ P + 1) (cm : ℕ) :
    ∀ k ≤ K, QEnvelope b ((d + 1) * (100 * (P + 1)) ^ (k + 1))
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
      let e := (d + 1) * (100 * (P + 1)) ^ (k + 1)
      have hp : 1 ≤ (100 * (P + 1)) ^ (k + 1) := one_le_pow₀ (by omega)
      have he : 1 ≤ e := by dsimp [e]; nlinarith
      have hde : d ≤ e := by dsimp [e]; nlinarith
      have hG := ih.newG hb hΘ hΘb hk' (cm := cm)
      have hD := QEnvelope.newD_degree hb hΘ hΘb hk' hc hcp hcg ih (cm := cm)
      have h := ih.sup hb1 (hG.sup hb1 hD)
      apply h.mono_exp hb1
      change max e (max (e + 14) (max (d + (e + 1) * (P + 1)) (e + 3) + 3)) ≤
        (d + 1) * (100 * (P + 1)) ^ ((k + 1) + 1)
      rw [pow_succ _ (k + 1), ← Nat.mul_assoc]
      change max e (max (e + 14) (max (d + (e + 1) * (P + 1)) (e + 3) + 3)) ≤ e * (100 * (P + 1))
      simp only [max_le_iff]
      constructor
      · nlinarith
      · constructor
        · nlinarith
        · have hep : P ≤ e * P := by nlinarith
          have h1 : d + (e + 1) * (P + 1) + 3 ≤ e * (100 * (P + 1)) := by nlinarith
          have h2 : e + 6 ≤ e * (100 * (P + 1)) := by nlinarith
          omega

def sharpIntegrandExp (d P K : ℕ) : ℕ := (d + 1) * (100 * (P + 1)) ^ (K + 3)

theorem qIntegrands_sharp_power_envelope {b Θ : ℝ} {d P K : ℕ} {cφ cψ : QC}
    (hb : 3 ≤ b) (hΘ : 0 ≤ Θ) (hΘb : Θ + 1 ≤ b)
    (hK : (K : ℝ) ≤ b) (hcφ : QEnvelope b d cφ) (hcψ : QEnvelope b d cψ)
    (hpφ : cφ.p ≤ P) (hgφ : cφ.g ≤ P + 1)
    (hpψ : cψ.p ≤ P) (hgψ : cψ.g ≤ P + 1) (cm : ℕ)
    {k : ℕ} (hk : k ≤ K) :
    QEnvelope b (sharpIntegrandExp d P K) (qGram (fun _ => 1) (fun _ => cφ) Θ cm k) ∧
    QEnvelope b (sharpIntegrandExp d P K)
      (qRes (fun _ => 1) (fun _ => cφ) Θ cm k (qSt (fun _ => 1) (fun _ => cφ) Θ cm k)) ∧
    QEnvelope b (sharpIntegrandExp d P K) (qZd (fun _ => 1) (fun _ => cφ) Θ cm k) ∧
    QEnvelope b (sharpIntegrandExp d P K) (qHs (fun _ => 1) (fun _ => cφ) Θ cm k) ∧
    QEnvelope b (sharpIntegrandExp d P K) (qMom (fun _ => 1) (fun _ => cφ) Θ cm (fun _ => cψ) k) := by
  have hb1 : 1 ≤ b := by linarith
  have hb2 : 2 ≤ b := by linarith
  have hk' : (k : ℝ) ≤ b := le_trans (show (k : ℝ) ≤ K by exact_mod_cast hk) hK
  have hm : ((min k cm : ℕ) : ℝ) ≤ b :=
    le_trans (show ((min k cm : ℕ) : ℝ) ≤ (k : ℝ) by exact_mod_cast min_le_left k cm) hk'
  let e := (d + 1) * (100 * (P + 1)) ^ (K + 1)
  have hp : 1 ≤ (100 * (P + 1)) ^ (K + 1) := one_le_pow₀ (by omega)
  have he : 1 ≤ e := by dsimp [e]; nlinarith
  have hde : d ≤ e := by dsimp [e]; nlinarith
  have hF : sharpIntegrandExp d P K = e * (100 * (P + 1)) ^ 2 := by
    dsimp [sharpIntegrandExp, e]
    rw [show K + 3 = (K + 1) + 2 by omega, pow_add, Nat.mul_assoc]
  have hsmall : e * (100 * (P + 1)) ≤ e * (100 * (P + 1)) ^ 2 :=
    Nat.mul_le_mul_left e (by nlinarith)
  have hep : P ≤ e * P := by nlinarith
  have hS : QEnvelope b e (qSt (fun _ => 1) (fun _ => cφ) Θ cm k) :=
    (qSt_sharp_power_envelope hb hΘ hΘb hK hcφ hpφ hgφ cm k hk).mono_exp hb1
      (Nat.mul_le_mul_left (d + 1) (pow_le_pow_right₀ (by omega : 1 ≤ 100 * (P + 1)) (by omega)))
  have hI := hcφ.comp_degree hb hpφ hgφ hS
  rw [← qInp_one_const cφ _ k] at hI
  have hA := hS.rowA hb hΘ hΘb hk' (cm := cm)
  have hpar := QEnvelope.par hΘ hΘb
  have hG := hI.mul hb2 hI
  have hR := hI.add hb2 ((hpar.mul hb2 hS).sum hb1 hm)
  have hZ := (hA.mul hb2 hI).sup hb1 (hA.mul hb2 hS)
  have hH := hS.mul hb2 (QEnvelope.coord hb1)
  have hM := hcψ.comp_degree hb hpψ hgψ hS
  refine ⟨hG.mono_exp hb1 ?_, hR.mono_exp hb1 ?_, hZ.mono_exp hb1 ?_,
    hH.mono_exp hb1 ?_, hM.mono_exp hb1 ?_⟩
  all_goals rw [hF]
  · nlinarith [hsmall]
  · have h1 : d + (e + 1) * (P + 1) + 1 ≤ e * (100 * (P + 1)) ^ 2 := by nlinarith [hsmall]
    have h2 : e + 4 ≤ e * (100 * (P + 1)) ^ 2 := by nlinarith [hsmall]
    omega
  · simp only [max_le_iff]
    constructor <;> nlinarith [hsmall]
  · nlinarith [hsmall]
  · nlinarith [hsmall]

#print axioms qSt_sharp_power_envelope
#print axioms qIntegrands_sharp_power_envelope

end TensorEngine.RatesGen
