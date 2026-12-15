/- A parametrised test read through the fitted chain: its empirical average of one class at the sample's cube
   parameter is its population average at the cube centre up to the summed local errors and the parameter distance of
   the sample to the centre (the three scalar errors of P484 §11 ride in that distance). -/
import TensorEngine.Proofs.DyckTracking.FitCross
import TensorEngine.Proofs.DyckTracking.FitCube

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k p : ℕ} {R : WithTop ℝ} {U : Usage C M L}

/-- P483 (59): the Stein factor carries the input floor to the output floor. -/
lemma edgeRatio_mul_profFloor (n : PosProfile C) (k : ℕ) :
    U.edgeRatio k n * profFloor n (U.skeleton.inputClass k) = profFloor n (U.skeleton.outputClass k) := by
  have hi : (0 : ℝ) < n.val (U.skeleton.inputClass k) := Nat.cast_pos.mpr (n.property _)
  have ho : (0 : ℝ) < n.val (U.skeleton.outputClass k) := Nat.cast_pos.mpr (n.property _)
  unfold Usage.edgeRatio profFloor
  rw [← sqrt_mul (by positivity)]
  congr 1
  change (n.val (U.skeleton.inputClass k) : ℝ) / n.val (U.skeleton.outputClass k) *
    ((minDim n.val : ℝ) / n.val (U.skeleton.inputClass k)) = _
  field_simp

/-- The read-path budget of the floor span, weighed by the Stein factor, is the refocusing sum plus a floor term. -/
lemma edgeRatio_budget_le {k t : ℕ} (hk : k < K) (ht : U.Opp t k) (n : PosProfile C)
    {ρ : ℝ} (hρ : size U K n ≤ ρ) :
    U.edgeRatio k n * wbudget (floorSpan U (profFloor n) n) k t (touched U k) ≤ U.refocusSum n k t +
      (k * k * k * (1 + k * k * (ρ + 1)) ^ (2 * k)) * profFloor n (U.skeleton.outputClass k) :=
  floorSpan_return n (fl := profFloor n) (S := ρ + 1) (N := k) (fun c => (profFloor_pos n c).le)
    (by linarith [one_le_size (U := U) (k := K) (n := n)]) (fun k' hk' r hr => by
      have ho := U.mem_partners.mp hr
      have := refocusSum_le_size (U := U) (n := n) (k := K) (hk'.trans_lt hk) ho.1
      linarith [profFloor_le_one n (U.skeleton.outputClass k')]) ht le_rfl (edgeRatio_mul_profFloor n k)

namespace FitData

variable (D : FitData U p)

/-- The chain laws of the fitted chain are probability measures at every parameter of the cube. -/
lemma isProbability (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun n => ‖thetaStar U n j‖) (h : Admissible U K)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n) (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j)
    (H : Population U id D.ρ K) {k : ℕ} (hk : k ≤ K) (n : PosProfile C) {x : Param p} (hx : inside x) :
    IsProbabilityMeasure (chainLaw D.Mn D.Sd k n x) :=
  isProbability_chainLaw n k fun j hj => ((D.psteps hJ hθ h htt h1 hρ hB H K le_rfl j (hj.trans_le hk)).bounds n hx).1

/-- A bound on an average of one test about the chain integral of another at the cube centre is one about the
population average of the second. -/
lemma centre_close (hJ : D.Jets K) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) {k : ℕ} (hk : k ≤ K)
    (H : Population U id D.ρ K) {a : C} {f f' : Row k → ℝ} {X : ℝ} {n : PosProfile C} (x : Sample U K R k)
    (hx : x.i.val = n) (hb : |emp x a f - ∫ u, f' u ∂chainLaw D.Mn D.Sd k n (fun _ => 1 / 2)| ≤ X) :
    |emp x a f - pop x.i f'| ≤ X := by
  subst hx
  rw [D.chain_centre hJ h htt hk (fun j hj => H.steps j (hj.trans_le hk))] at hb
  exact hb

/-- A parametrised test reading class `a`, through the fitted chain at a sample matching the cube. -/
theorem theta_test_close (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun n => ‖thetaStar U n j‖) (h : Admissible U K)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n) (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j)
    (H : Population U id D.ρ K) (hk : k ≤ K) (q : ℕ) (a : C) :
    ∃ (B B₁ : ℝ) (c c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ 0 ≤ B₁ ∧ ∀ (n : PosProfile C) (A : ℝ) (w : ℕ → ℝ) (F : Row k → Jet p),
      POsc A q (fun _ => w) F → (∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0) →
      ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ),
        (∀ j ≤ k, POsc (A * B₁ * D.ρ n ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y) ∧
        ∀ (x : Sample U K R k), x.i.val = n → ∀ (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), inside z →
          (∀ j, |z j - 1 / 2| ≤ d) → Matches D.tt D.Mn D.Sd z x → LocalGood a D.tt G thr ε x →
          (∀ j, 0 ≤ thr j + ε j) →
          |emp x a (fun u => F u (base p) z) - pop x.i (fun u => F u (base p) fun _ => 1 / 2)| ≤
            ∑ j ∈ range k, (thr j + ε j) + p * (A * B * D.ρ n ^ c) * d := by
  have hs := D.psteps hJ hθ h htt h1 hρ hB H K le_rfl
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ :=
    test_close (R := R) (Λ := chainLaw D.Mn D.Sd) (bw := fitWeights U id profFloor)
    h hk htt h1 (fun j hj => hs j (hj.trans_le hk))
    (fun j hj n x hx => D.isProbability hJ hθ h htt h1 hρ hB H (hj.trans hk) n hx) (fun n x => by
      rw [chainLaw, Subsingleton.elim (0 : Row 0) Fin.elim0])
    (fun n k' j hj => floorSpan_class U hj) q a
  refine ⟨B, B₁, c, c₁, r, hB0, hB1, fun n A w F hF hw => ?_⟩
  obtain ⟨G, v, -, hG, hR, T'⟩ := T n A (fun _ => w) F hF (fun _ j hj hc => hw j hj hc)
  exact ⟨G, v, hG, hR, fun x hx thr ε z d hz hd hm hg hη => D.centre_close hJ h htt hk H x hx
    (T' x hx thr ε z (fun _ => 1 / 2) d hz (fun _ => ⟨by norm_num, by norm_num⟩) hm hd hg hη)⟩

/-- The coordinate of a first use times a parametrised test of its class, through the fitted chain. -/
theorem theta_cross_test_close (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun n => ‖thetaStar U n j‖) (h : Admissible U K)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ n, 1 ≤ D.ρ n) (hρ : ∀ n, size U K n ≤ D.ρ n) (hB : ∀ j, 0 ≤ D.B j)
    (H : Population U id D.ρ K) (hk : k ≤ K) (q : ℕ) (a : C) :
    ∃ (B B₁ : ℝ) (c c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ 0 ≤ B₁ ∧ ∀ (n : PosProfile C) (t : ℕ), t < k → U.partners t = ∅ →
      U.skeleton.outputClass t = a → ∀ (A : ℝ) (w : ℕ → ℝ) (F : Row k → Jet p), POsc A q (fun _ => w) F →
      (∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0) →
      ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ),
        (∀ j ≤ k, POsc (A * B₁ * D.ρ n ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y) ∧
        ∀ (x : Sample U K R k), x.i.val = n → ∀ (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), inside z →
          (∀ j, |z j - 1 / 2| ≤ d) → Matches D.tt D.Mn D.Sd z x → LocalGood a D.tt G thr ε x →
          (∀ j, 0 ≤ thr j + ε j) →
          |emp x a (tag t fun u => F u (base p) z) - pop x.i (tag t fun u => F u (base p) fun _ => 1 / 2)| ≤
            ∑ j ∈ range k, (thr j + ε j) + p * (B * D.ρ n ^ c * A * wbudget (fitWeights U id profFloor n) k t w) * d := by
  have hs := D.psteps hJ hθ h htt h1 hρ hB H K le_rfl
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ := test_cross (R := R) (Λ := chainLaw D.Mn D.Sd)
    (bw := fitWeights U id profFloor) h hk htt h1 (fun j hj => hs j (hj.trans_le hk))
    (fun j hj n x hx => D.isProbability hJ hθ h htt h1 hρ hB H (hj.trans hk) n hx) (fun n x => by
      rw [chainLaw, Subsingleton.elim (0 : Row 0) Fin.elim0])
    (fun n k' j hj => floorSpan_class U hj) q a
  refine ⟨B, B₁, c, c₁, r, hB0, hB1, fun n t htk hu hta A w F hF hw => ?_⟩
  obtain ⟨G, v, hG, hR, T'⟩ := T n t htk hu hta A w F hF (fun j hj hc => hw j hj hc)
  exact ⟨G, v, hG, hR, fun x hx thr ε z d hz hd hm hg hη => D.centre_close hJ h htt hk H x hx
    (T' x hx thr ε z (fun _ => 1 / 2) d hz (fun _ => ⟨by norm_num, by norm_num⟩) hm hd hg hη)⟩

end FitData

end TensorEngine.DyckTracking
