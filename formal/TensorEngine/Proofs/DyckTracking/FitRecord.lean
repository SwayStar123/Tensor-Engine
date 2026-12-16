/- A parametrised test read through the fitted chain: its empirical average of one class at the sample's cube
   parameter is its population average at the cube centre up to the summed local errors and the parameter distance of
   the sample to the centre (the three scalar errors of P484 §11 ride in that distance). -/
import TensorEngine.Proofs.DyckTracking.FitCross
import TensorEngine.Proofs.DyckTracking.FitCube

open MeasureTheory Finset Real

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {ι C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k p : ℕ} {R : WithTop ℝ} {U : Usage C M L}
  {N : ι → PosProfile C}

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

/-- A parametrised test `F` read through the chain `G` of class `a`: at a matching cube parameter within `d` of the centre,
the average of `F` over a sample is within the summed local errors and `p * Cb * d` of its population average at the
centre. -/
def SlotTest (K : ℕ) (R : WithTop ℝ) (E : FitData U N p) (ix : ι) (a : C) (k : ℕ) (G : ∀ j, Row j → Jet p)
    (F : Row k → Jet p) (Cb : ℝ) : Prop :=
  ∀ x : Sample U K R k, x.i.val = N ix → ∀ (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), inside z →
    (∀ j, |z j - 1 / 2| ≤ d) → Matches ix E.tt E.Mn E.Sd z x → LocalGood a E.tt G thr ε x →
    (∀ j, 0 ≤ thr j + ε j) →
    |emp x a (fun u => F u (base p) z) - pop x.i (fun u => F u (base p) fun _ => 1 / 2)| ≤
      (∑ j ∈ range k, (thr j + ε j)) + p * Cb * d

namespace FitData

variable (D : FitData U N p)

/-- The chain laws of the fitted chain are probability measures at every parameter of the cube. -/
lemma isProbability (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun i => ‖thetaStar U (N i) j‖) (h : Admissible U K)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ i, 1 ≤ D.ρ i) (hρ : ∀ i, size U K (N i) ≤ D.ρ i) (hB : ∀ j, 0 ≤ D.B j)
    (H : Population U N D.ρ K) {k : ℕ} (hk : k ≤ K) (i : ι) {x : Param p} (hx : inside x) :
    IsProbabilityMeasure (chainLaw D.Mn D.Sd k i x) :=
  isProbability_chainLaw i k fun j hj => ((D.psteps hJ hθ h htt h1 hρ hB H K le_rfl j (hj.trans_le hk)).bounds i hx).1

/-- A bound on an average of one test about the chain integral of another at the cube centre is one about the
population average of the second. -/
lemma centre_close (hJ : D.Jets K) (h : Admissible U K) (htt : ∀ j < K, Link U j (D.tt j)) {k : ℕ} (hk : k ≤ K)
    (H : Population U N D.ρ K) {a : C} {f f' : Row k → ℝ} {X : ℝ} {i : ι} (x : Sample U K R k)
    (hx : x.i.val = N i) (hb : |emp x a f - ∫ u, f' u ∂chainLaw D.Mn D.Sd k i (fun _ => 1 / 2)| ≤ X) :
    |emp x a f - pop x.i f'| ≤ X := by
  rw [D.chain_centre hJ h htt hk (fun j hj => H.steps j (hj.trans_le hk))] at hb
  rw [← hx] at hb
  exact hb

/-- A parametrised test reading class `a`, through the fitted chain at a sample matching the cube. -/
theorem theta_test_close (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun i => ‖thetaStar U (N i) j‖) (h : Admissible U K)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ i, 1 ≤ D.ρ i) (hρ : ∀ i, size U K (N i) ≤ D.ρ i) (hB : ∀ j, 0 ≤ D.B j)
    (H : Population U N D.ρ K) (hk : k ≤ K) (q : ℕ) (a : C) :
    ∃ (B B₁ : ℝ) (c c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ 0 ≤ B₁ ∧ ∀ (i : ι) (A : ℝ) (w : ℕ → ℝ) (F : Row k → Jet p),
      POsc A q (fun _ => w) F → (∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0) →
      ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ),
        (∀ j ≤ k, POsc (A * B₁ * D.ρ i ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y) ∧
        SlotTest K R D i a k G F (A * B * D.ρ i ^ c) := by
  have hs := D.psteps hJ hθ h htt h1 hρ hB H K le_rfl
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ :=
    test_close (R := R) (Λ := chainLaw D.Mn D.Sd) (bw := fitWeights U N fun i => profFloor (N i))
    h hk htt h1 (fun j hj => hs j (hj.trans_le hk))
    (fun j hj i x hx => D.isProbability hJ hθ h htt h1 hρ hB H (hj.trans hk) i hx) (fun i x => by
      rw [chainLaw, Subsingleton.elim (0 : Row 0) Fin.elim0])
    (fun i k' j hj => floorSpan_class U hj) q a
  refine ⟨B, B₁, c, c₁, r, hB0, hB1, fun i A w F hF hw => ?_⟩
  obtain ⟨G, v, -, hG, hR, T'⟩ := T i A (fun _ => w) F hF (fun _ j hj hc => hw j hj hc)
  exact ⟨G, v, hG, hR, fun x hx thr ε z d hz hd hm hg hη => D.centre_close hJ h htt hk H x hx
    (T' x thr ε z (fun _ => 1 / 2) d hz (fun _ => ⟨by norm_num, by norm_num⟩) hm hd hg hη)⟩

/-- The coordinate of a first use times a parametrised test of its class, through the fitted chain. -/
theorem theta_cross_test_close (hJ : D.Jets K) (hθ : ∀ j < K, Ctl D.ρ fun i => ‖thetaStar U (N i) j‖) (h : Admissible
    U K)
    (htt : ∀ j < K, Link U j (D.tt j)) (h1 : ∀ i, 1 ≤ D.ρ i) (hρ : ∀ i, size U K (N i) ≤ D.ρ i) (hB : ∀ j, 0 ≤ D.B j)
    (H : Population U N D.ρ K) (hk : k ≤ K) (q : ℕ) (a : C) :
    ∃ (B B₁ : ℝ) (c c₁ : ℕ) (r : ℕ → ℕ), 0 ≤ B ∧ 0 ≤ B₁ ∧ ∀ (i : ι) (t : ℕ), t < k → U.partners t = ∅ →
      U.skeleton.outputClass t = a → ∀ (A : ℝ) (w : ℕ → ℝ) (F : Row k → Jet p), POsc A q (fun _ => w) F →
      (∀ j < k, U.skeleton.outputClass j ≠ a → w j = 0) →
      ∃ (G : ∀ j, Row j → Jet p) (v : ℕ → Mask p → ℕ → ℝ),
        (∀ j ≤ k, POsc (A * B₁ * D.ρ i ^ c₁) (r j) (v j) (G j)) ∧
        (∀ j ≤ k, ∀ a' y, inside y → Reads U a fun u => G j u a' y) ∧
        ∀ (x : Sample U K R k), x.i.val = N i → ∀ (thr ε : ℕ → ℝ) (z : Param p) (d : ℝ), inside z →
          (∀ j, |z j - 1 / 2| ≤ d) → Matches i D.tt D.Mn D.Sd z x → LocalGood a D.tt G thr ε x →
          (∀ j, 0 ≤ thr j + ε j) →
          |emp x a (tag t fun u => F u (base p) z) - pop x.i (tag t fun u => F u (base p) fun _ => 1 / 2)| ≤
            ∑ j ∈ range k, (thr j + ε j) + p * (B * D.ρ i ^ c * A * wbudget (fitWeights U N (fun i => profFloor (N
                i)) i) k t w) * d := by
  have hs := D.psteps hJ hθ h htt h1 hρ hB H K le_rfl
  obtain ⟨B, B₁, c, c₁, r, hB0, hB1, T⟩ := test_cross (R := R) (Λ := chainLaw D.Mn D.Sd)
    (bw := fitWeights U N fun i => profFloor (N i)) h hk htt h1 (fun j hj => hs j (hj.trans_le hk))
    (fun j hj i x hx => D.isProbability hJ hθ h htt h1 hρ hB H (hj.trans hk) i hx) (fun i x => by
      rw [chainLaw, Subsingleton.elim (0 : Row 0) Fin.elim0])
    (fun i k' j hj => floorSpan_class U hj) q a
  refine ⟨B, B₁, c, c₁, r, hB0, hB1, fun i t htk hu hta A w F hF hw => ?_⟩
  obtain ⟨G, v, hG, hR, T'⟩ := T i t htk hu hta A w F hF (fun j hj hc => hw j hj hc)
  exact ⟨G, v, hG, hR, fun x hx thr ε z d hz hd hm hg hη => D.centre_close hJ h htt hk H x hx
    (T' x thr ε z (fun _ => 1 / 2) d hz (fun _ => ⟨by norm_num, by norm_num⟩) hm hd hg hη)⟩

end FitData

end TensorEngine.DyckTracking
