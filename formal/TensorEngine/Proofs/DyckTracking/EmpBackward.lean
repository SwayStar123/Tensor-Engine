/- Build backward test families over the entire fitted parameter cube.
   Zero-scale steps use their fixed reconstruction, not density differentiation. -/
import TensorEngine.Proofs.DyckTracking.EmpFreeze
import TensorEngine.Proofs.DyckTracking.PTransition

open MeasureTheory ProbabilityTheory Finset Real
open scoped Classical

noncomputable section

namespace TensorEngine.DyckTracking.Empirical

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable

variable {C : Type} {M k p q : ℕ} {U : Usage C M 0} {a : C} {A : ℝ} {F : Row k → Jet p}

def Nice (F : Row k → Jet p) := ∃ A q, PFam A q F

lemma enlarge (hF : PFam A q F) {D : ℝ} {r : ℕ} (hD : A ≤ D) (hr : q ≤ r) : PFam D r F where
  nonneg := hF.nonneg.trans hD
  meas := hF.meas
  reg := hF.reg
  growth u b z hz := (hF.growth u b z hz).trans (mul_le_mul hD
    (pow_le_pow_right₀ (one_le_one_add_norm _) hr) (by positivity) (hF.nonneg.trans hD))

lemma coarse (hF : PFam A q F) : POsc A q (fun _ _ => 2) F where
  nonneg := hF.nonneg
  weights _ _ := by norm_num
  mono _ _ _ _ := le_rfl
  meas := hF.meas
  reg := hF.reg
  growth := hF.growth
  osc _ _ u v _ b z hz := by
    rw [mul_two, add_mul]
    exact (abs_sub _ _).trans (add_le_add
      ((hF.growth _ b z hz).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (add_le_add le_rfl (norm_fst_le (u,v))) q) hF.nonneg))
      ((hF.growth _ b z hz).trans (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity)
        (add_le_add le_rfl (norm_snd_le (u,v))) q) hF.nonneg)))

/-- A kernel can be pulled back on the cube, preserving the output class. -/
def Channel (U : Usage C M 0) (m : Param p → Row k → ℝ) (s : Param p → ℝ) : Prop :=
  (∀ z, inside z → Reads U (U.skeleton.outputClass k) (m z)) ∧
  ∀ F : Row (k+1) → Jet p, Nice F → ∃ G : Row k → Jet p, Nice G ∧
    ∀ z, inside z → (fun u => G u (base p) z) = kernel (m z) (s z) (fun u => F u (base p) z)

lemma Channel.live {J : Jet p} {S l : ℝ} (hm : Nice F)
    (hr : ∀ z, inside z → Reads U (U.skeleton.outputClass k) (fun u => F u (base p) z)) (hs : Std S l J) :
    Channel U (fun z u => F u (base p) z) (J (base p)) := by
  obtain ⟨B, d, hB⟩ := hm
  refine ⟨hr, fun G hG => ?_⟩
  obtain ⟨A, q, ha⟩ := hG
  have hh := kernel_posc (coarse ha) (coarse (enlarge hB le_rfl (Nat.le_succ d))) hs (Nat.succ_pos d)
  exact ⟨_, ⟨_, _, hh.toPFam⟩, fun z hz => funext (stepRow_base
    (fun b => (ha.at b hz).1) (hs.low_pos.trans_le (hs.low z hz)))⟩

lemma Channel.dead {m : Row k → ℝ} (hm : Measurable m) (hp : PolyBounded m)
    (hr : Reads U (U.skeleton.outputClass k) m) :
    Channel U (fun _ : Param p => m) (fun _ => 0) := by
  obtain ⟨B, hB, d, hb⟩ := hp.exists_nonneg
  refine ⟨fun _ _ => hr, fun F hF => ?_⟩
  obtain ⟨A, q, ha⟩ := hF
  have hA := ha.nonneg
  let g (u : Row k) := append u (m u)
  have hg : Measurable g := (measurable_snoc _).comp (measurable_id.prodMk hm)
  refine ⟨fun u => F (g u), ⟨A*(1+B)^q, (d+1)*q, by positivity, ha.meas.comp hg,
    fun u => ha.reg _, fun u b z hz => ?_⟩, fun z hz => ?_⟩
  · have h1 := one_le_one_add_norm u
    have hu : 1 + ‖u‖ + |m u| ≤ (1+B)*(1 + ‖u‖)^(d+1) := by
      rw [add_mul, one_mul]
      exact add_le_add (le_self_pow₀ h1 (by omega))
        ((hb u).trans (mul_le_mul_of_nonneg_left (pow_le_pow_right₀ h1 (Nat.le_succ _)) hB))
    refine (growth_append hA (fun v => ha.growth v b z hz) u (m u)).trans ?_
    rw [mul_assoc, pow_mul, ← mul_pow]
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hu _) hA
  · funext u
    simp [kernel, g]

lemma pullback {m : Param p → Row k → ℝ} {s : Param p → ℝ} (hc : Channel U m s)
    {G : Row (k+1) → Jet p} (hg : Nice G)
    (hr : ∀ z, inside z → Reads U a (fun u => G u (base p) z)) :
    ∃ H : Row k → Jet p, Nice H ∧ (∀ z, inside z → Reads U a (fun u => H u (base p) z)) ∧
      ∀ z, inside z → kernel (m z) (s z) (fun u => G u (base p) z) = fun u => H u (base p) z := by
  obtain ⟨H, hh, he⟩ := hc.2 G hg
  refine ⟨H, hh, fun z hz => ?_, fun z hz => (he z hz).symm⟩
  rw [he z hz]
  by_cases eq : U.skeleton.outputClass k = a
  · subst a
    exact (hr z hz).kernel (hc.1 z hz) _
  rw [kernel_inactive (hr z hz) eq]
  intro u v huv
  exact hr z hz _ _ fun j hj => by
    cases j using Fin.lastCases with
    | last => simp [append]
    | cast j => simpa [append] using huv j hj

variable {m : ∀ j, Param p → Row j → ℝ} {sc : ℕ → Param p → ℝ}

/-- The whole backward family is constructed before drawing the sample.
The regularity and growth envelopes are common to every prefix. -/
theorem backward (hc : ∀ j < k, Channel U (m j) (sc j)) (hf : Nice F)
    (hr : ∀ z, inside z → Reads U a (fun u => F u (base p) z)) :
    ∃ (G : ∀ j, Row j → Jet p) (A : ℝ) (q : ℕ), 0 ≤ A ∧ G k = F ∧ Chain U a k A q G ∧
      ∀ j < k, ∀ z, inside z →
        kernel (m j z) (sc j z) (fun u => G (j+1) u (base p) z) = fun u => G j u (base p) z := by
  induction k with
  | zero =>
    exact ⟨Function.update (fun _ _ => 0) 0 F, 1, 0, zero_le_one, Function.update_self _ _ _,
      ⟨fun _ h => False.elim (Nat.not_lt_zero _ h), fun _ h => False.elim (Nat.not_lt_zero _ h)⟩,
      fun _ h => False.elim (Nat.not_lt_zero _ h)⟩
  | succ k ih =>
    obtain ⟨H, hh, hr', he⟩ := pullback (hc k (Nat.lt_succ_self _)) hf hr
    obtain ⟨G, B, r, _, hG, hchain, hback⟩ :=
      ih (fun j hj => hc j (hj.trans (Nat.lt_succ_self _))) hh hr'
    obtain ⟨A, q, ha⟩ := hf
    let T := Function.update G (k+1) F
    have htop : T (k+1) = F := Function.update_self _ _ _
    have ht (i) (hi : i ≤ k) : T i = G i := Function.update_of_ne (by omega) _ _
    refine ⟨T, max B A, max r q, le_max_of_le_right ha.nonneg, htop, ⟨fun j hj => ?_, fun j hj => ?_⟩, fun j hj z hz => ?_⟩
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      · rw [ht _ hj]
        exact enlarge (hchain.regular _ hj) (le_max_left _ _) (le_max_left _ _)
      · rw [htop]
        exact enlarge ha (le_max_right _ _) (le_max_right _ _)
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      · rw [ht _ hj]
        exact hchain.reads _ hj
      · rw [htop]
        exact hr
    · rcases Nat.lt_succ_iff_lt_or_eq.mp hj with hj | rfl
      · rw [ht _ hj, ht _ hj.le]
        exact hback _ hj z hz
      · rw [htop, ht _ le_rfl, hG]
        exact he z hz

section Sample

variable [Fintype C] [DecidableEq C] [Nonempty C] {K : ℕ} {R : WithTop ℝ}

/-- The coordinates encode exactly the observed regressions and scales;
they may be selected using the entire terminal sample. -/
def Realizes (m : ∀ j, Param p → Row j → ℝ) (sc : ℕ → Param p → ℝ) (z : Param p) :
    ∀ {k}, Sample U K R k → Prop
  | 0, _ => True
  | j+1, x => m j z = center x.prev ∧ sc j z = sigma x.prev ∧ Realizes m sc z x.prev

lemma Realizes.matches {G : ∀ j, Row j → Jet p} {z : Param p} {x : Sample U K R k}
    (hm : Realizes m sc z x) (hb : ∀ j < k, kernel (m j z) (sc j z)
      (fun u => G (j+1) u (base p) z) = fun u => G j u (base p) z) : Matches G z x := by
  induction k with
  | zero => trivial
  | succ k ih =>
    obtain ⟨he, hs, hp⟩ := hm
    exact ⟨he ▸ hs ▸ hb k (Nat.lt_succ_self _), ih hp (fun j hj => hb j (hj.trans (Nat.lt_succ_self _)))⟩

/-- The probability estimate now has no backward-chain or matching-test
premise. It is simultaneous in all parameters encoding the sampled kernels. -/
theorem channel_tail (h : FreeReusable U K) (hk : k ≤ K) (hc : ∀ j < k, Channel U (m j) (sc j))
    (hf : Nice F) (hr : ∀ z, inside z → Reads U a (fun u => F u (base p) z)) :
    ∃ (A : ℝ) (q : ℕ), 0 ≤ A ∧ ∀ (i : Region U K R) (η : ℝ), 0 < η → ∀ (s : ℕ) (Mo : ℝ),
      seedLaw i k {e | let y : Sample U K R k := ⟨i,e⟩
        Safe a s q A Mo η y ∧ ∃ z, inside z ∧ Realizes m sc z y ∧
          k * (2 * (η * floorScale i a)) <
            |emp y a (fun u => F u (base p) z) - frozen y (fun u => F u (base p) z)|} ≤
        k * cost p s η Mo (least i) := by
  obtain ⟨G, A, q, hA, he, hg, hb⟩ := backward hc hf hr
  refine ⟨A, q, hA, fun i η hη s Mo => (measure_mono ?_).trans (frozen_tail i h hk hg hη s Mo)⟩
  rintro e ⟨hs, z, hz, hm, hbad⟩
  exact ⟨hs, z, hz, hm.matches (fun j hj => hb j hj z hz), by simpa only [he] using hbad⟩

end Sample
end TensorEngine.DyckTracking.Empirical
