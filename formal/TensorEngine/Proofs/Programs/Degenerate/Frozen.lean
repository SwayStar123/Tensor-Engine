/- The NETSOR⊤+ master theorem WITHOUT any rank or nondegeneracy hypothesis, for mean-square stable
   nonlinearities, via the frozen program (round 3).

   The frozen program F replaces every moment in the inputs by its limit value m*_b (`phiFrozen`). F is moment-free,
   hence rank stable (`rankStableG_of_momentFree`), so its master theorem holds at every stage (`good_frozen`); and
   F has the SAME limit as the original program P (`thetaStar_frozen`: the limit parameters coincide, since P's
   limit row map reads the moments from the limit parameters, which are m*). P and F run on the same matrices; if
   along F's arrays the inputs are mean-square stable (`StabAlong`), the moments have stable averages
   (`AvgStabAlong`) and F's moment averages converge, the program stability theorem (`Stab.gvars_msClose'`,
   operator-norm bound discharged) keeps every G-var of P within o(1) of F's in mean square, by induction over
   instructions with the moments (`frozen_close`); test averages of degree 1 transfer (`Stab.avg_limit_transfer`).
   `MsStab` / `AvgStab` give the stability along every good array, and F's arrays are good. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Programs.Degenerate.FrozenStab
import TensorEngine.Proofs.Programs.Degenerate.Rank
import TensorEngine.Proofs.Programs.General.X.MCalc
import TensorEngine.Proofs.Programs.Stability.Program

open MeasureTheory ProbabilityTheory Finset Filter Topology

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- The frozen nonlinearities (horizon K): the moments replaced by their limit values. -/
def phiFrozen (K : ℕ) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun a _ u =>
  if a < K then φ a (fun c : Fin a => momStar mat tr σ φ ψ K c) u else 0

lemma momentFree_phiFrozen (K : ℕ) : MomentFree (phiFrozen mat tr σ φ ψ K) := fun _ _ _ _ => rfl

lemma pg_star4_eq {K k b : ℕ} (hb : b < k) :
    pg (thetaStarG mat tr σ φ ψ K k) 4 b b = momStar mat tr σ φ ψ K b :=
  momStar_eq mat tr σ φ ψ hb

/-- The limit moment m*_b as an expectation over the horizon-K limit row map (stage invariance; the marginal of
    N(0, I_K) on the first b coordinates), when its integrand is measurable along the stage-b row map. -/
lemma momStar_full {φ ψ} {K b : ℕ} (hb : b < K)
    (hg : Measurable fun u : Fin b → ℝ => ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) u)) :
    momStar mat tr σ φ ψ K b = ∫ ξ, ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (fun c : Fin b => zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ (Fin.castLE hb.le c)) ∂(stdPi K) := by
  set g : (Fin b → ℝ) → ℝ := fun u => ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
    (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) u)
  have key : ∫ ξ, g (fun i => ξ (Fin.castLE hb.le i)) ∂(stdPi K) = ∫ u, g u ∂(stdPi b) := by
    conv_rhs => rw [← stdPi_map_castLE K b hb.le]
    rw [integral_map (measurable_restrict_castLE hb.le).aemeasurable hg.aestronglyMeasurable]
  have hm : (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c) = fun c : Fin b => momStar mat tr σ φ ψ K c :=
    funext fun c => pg_star4_eq mat tr σ φ ψ c.isLt
  simp only [zG_stage mat tr σ φ ψ hb.le]
  refine Eq.trans ?_ key.symm
  show ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c) _ ∂(stdPi b) = _
  rw [hm]

/-- The moment integrand of a jointly pseudo-Lipschitz program is measurable along a row map. -/
lemma measurable_psi_zG {φ ψ} (hφ : JointPL φ) (hψ : JointPL ψ) {b : ℕ} (m : Fin b → ℝ) (θ : ParG b) :
    Measurable fun u : Fin b → ℝ => ψ b m (zG mat tr σ φ b θ u) := by
  obtain ⟨L, p, hpl⟩ := hψ b
  have happ : Continuous fun u : Fin b → ℝ => (Fin.append m (zG mat tr σ φ b θ u) : Fin (b + b) → ℝ) := by
    refine continuous_pi fun i => ?_
    refine Fin.addCases (fun a => ?_) (fun a => ?_) i
    · simp only [Fin.append_left]
      exact continuous_const
    · simp only [Fin.append_right]
      exact (continuous_apply a).comp (continuous_zGM mat tr σ hφ θ)
  exact ((hpl.continuous.comp happ).congr fun u => (jointPL_apply (f := ψ) b _ _).symm).measurable

/-! ### The frozen program has the same limit -/

section SameLimit

variable {K : ℕ}

lemma inpM_frozen {m k' a : ℕ} (θ θ' : ParG m) (ha : a < K)
    (h4 : ∀ b < a, pg θ 4 b b = momStar mat tr σ φ ψ K b) (u : Fin k' → ℝ) :
    inpM σ (phiFrozen mat tr σ φ ψ K) θ' k' a u = inpM σ φ θ k' a u := by
  unfold inpM phiFrozen
  split_ifs with h1
  · congr 2
    funext b
    exact (h4 b b.isLt).symm
  · rfl

lemma stG_frozen : ∀ (k : ℕ), k ≤ K → ∀ (θ : ParG k), (∀ b < k, pg θ 4 b b = momStar mat tr σ φ ψ K b) →
    ∀ e, stG mat tr σ (phiFrozen mat tr σ φ ψ K) k θ e = stG mat tr σ φ k θ e
  | 0, _, _, _, _ => funext fun c => c.elim0
  | k + 1, hk, θ, h4, e => by
      have h4' : ∀ b < k, pg (restP θ) 4 b b = momStar mat tr σ φ ψ K b := fun b hb => by
        rw [pg_restP θ 4 hb hb]
        exact h4 b (hb.trans (Nat.lt_succ_self k))
      show Fin.snoc (α := fun _ => Fin 2 → ℝ) (stG mat tr σ (phiFrozen mat tr σ φ ψ K) k (restP θ) (Fin.init e)) _
        = Fin.snoc (α := fun _ => Fin 2 → ℝ) (stG mat tr σ φ k (restP θ) (Fin.init e)) _
      rw [stG_frozen k (Nat.le_of_succ_le hk) (restP θ) h4' (Fin.init e)]
      congr 2
      unfold newD
      rw [inpM_frozen mat tr σ φ ψ θ θ (Nat.lt_of_succ_le hk) (fun b hb => h4 b (hb.trans (Nat.lt_succ_self k)))]

lemma zG_frozen {k : ℕ} (hk : k ≤ K) (θ : ParG k) (h4 : ∀ b < k, pg θ 4 b b = momStar mat tr σ φ ψ K b) :
    zG mat tr σ (phiFrozen mat tr σ φ ψ K) k θ = zG mat tr σ φ k θ := by
  funext e c
  unfold zG
  rw [stG_frozen mat tr σ φ ψ k hk θ h4 e]

lemma gramG_frozen {k : ℕ} (hk : k < K) (θ : ParG k) (h4 : ∀ b < k, pg θ 4 b b = momStar mat tr σ φ ψ K b) :
    gramG mat tr σ (phiFrozen mat tr σ φ ψ K) k θ = gramG mat tr σ φ k θ := by
  funext a b
  unfold gramG
  rw [zG_frozen mat tr σ φ ψ hk.le θ h4]
  have hin : ∀ c u, inpM σ (phiFrozen mat tr σ φ ψ K) θ k c u = inpM σ φ θ k c u := fun c u => by
    by_cases hc : c ≤ k
    · exact inpM_frozen mat tr σ φ ψ θ θ (lt_of_le_of_lt hc hk) (fun b hb => h4 b (lt_of_lt_of_le hb hc)) u
    · unfold inpM
      rw [dif_neg hc, dif_neg hc]
  simp only [hin]

theorem thetaStar_frozen : ∀ k, k ≤ K →
    thetaStarG mat tr σ (phiFrozen mat tr σ φ ψ K) ψ K k = thetaStarG mat tr σ φ ψ K k
  | 0, _ => rfl
  | k + 1, hk => by
      have hkK : k < K := Nat.lt_of_succ_le hk
      have ih := thetaStar_frozen k hkK.le
      set θ := thetaStarG mat tr σ φ ψ K k with hθ
      have h4 : ∀ b < k, pg θ 4 b b = momStar mat tr σ φ ψ K b := fun b hb => pg_star4_eq mat tr σ φ ψ hb
      show growP (thetaStarG mat tr σ (phiFrozen mat tr σ φ ψ K) ψ K k)
          (newRowStar mat tr σ (phiFrozen mat tr σ φ ψ K) ψ K k
            (thetaStarG mat tr σ (phiFrozen mat tr σ φ ψ K) ψ K k))
        = growP θ (newRowStar mat tr σ φ ψ K k θ)
      rw [ih]
      congr 1
      funext t q
      have hz := zG_frozen mat tr σ φ ψ hkK.le θ h4
      have hs := stG_frozen mat tr σ φ ψ k hkK.le θ h4
      have hg := gramG_frozen mat tr σ φ ψ hkK θ h4
      have hi : ∀ u, inpM σ (phiFrozen mat tr σ φ ψ K) θ k k u = inpM σ φ θ k k u := fun u =>
        inpM_frozen mat tr σ φ ψ θ θ hkK h4 u
      fin_cases q <;> simp [newRowStar, hz, hs, hg, hi]

end SameLimit

/-! ### The frozen program obeys the master theorem at every stage -/

variable {φ ψ}

/-- A program pseudo-Lipschitz in the row at the limit moments freezes to a jointly pseudo-Lipschitz program. -/
lemma jointPL_phiFrozen_of_pl {K : ℕ}
    (h : ∀ a < K, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ a (fun c : Fin a => momStar mat tr σ φ ψ K c)) L p) :
    JointPL (phiFrozen mat tr σ φ ψ K) := by
  intro a
  by_cases ha : a < K
  · obtain ⟨L, p, h⟩ := h a ha
    have : Plx fun v : Fin (a + a) → ℝ => φ a (fun c : Fin a => momStar mat tr σ φ ψ K c)
        (fun c => v (Fin.natAdd a c)) :=
      LocPL.comp_pl h (F := fun c _ v => v (Fin.natAdd a c)) fun c => plx_coord _
    obtain ⟨L', p', h'⟩ := this.pl
    exact ⟨L', p', fun u v => by simpa only [phiFrozen, if_pos ha] using h' u v⟩
  · exact ⟨0, 0, fun u v => by simp [phiFrozen, ha]⟩

lemma jointPL_phiFrozen {K : ℕ} (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c)) :
    JointPL (phiFrozen mat tr σ φ ψ K) :=
  jointPL_phiFrozen_of_pl mat tr σ fun a ha => (hφS a ha).1

/-- A jointly pseudo-Lipschitz φ is pseudo-Lipschitz in the row at fixed moments. -/
lemma JointPL.pl_moments (hφ : JointPL φ) (a : ℕ) (m : Fin a → ℝ) : ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (φ a m) L p := by
  obtain ⟨L, p, h⟩ := hφ a
  have hF : ∀ j : Fin (a + a), LocPL (fun (_ : ℝ) (u : Fin a → ℝ) => (Fin.append m u : Fin (a + a) → ℝ) j) 0 := by
    intro j
    refine Fin.addCases (fun b => ?_) (fun c => ?_) j
    · simp only [Fin.append_left]
      exact LocPL.const _
    · simp only [Fin.append_right]
      exact plx_coord _
  obtain ⟨L', p', h'⟩ := (LocPL.comp_pl h hF).pl_at
  exact ⟨L', p', fun u v => by simpa only [Fin.append_left, Fin.append_right] using h' u v⟩

/-- A jointly pseudo-Lipschitz φ freezes to a jointly pseudo-Lipschitz program. -/
lemma jointPL_phiFrozen_of {K : ℕ} (hφ : JointPL φ) : JointPL (phiFrozen mat tr σ φ ψ K) :=
  jointPL_phiFrozen_of_pl mat tr σ fun a _ => hφ.pl_moments a _

/-- **The frozen program obeys the master theorem at every stage**, for any jointly pseudo-Lipschitz frozen program. -/
theorem good_frozen_of_jointPL (hψ : JointPL ψ) {K : ℕ} (hφF : JointPL (phiFrozen mat tr σ φ ψ K)) {k : ℕ}
    (hk : k ≤ K) :
    Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) := by
  have hOK := pivotsOK_of_rankStable mat tr σ
    (rankStableG_of_momentFree mat tr σ hφF hψ (momentFree_phiFrozen mat tr σ φ ψ K) K) k
  have h4 : ∀ b < k, pg (thetaStarG mat tr σ φ ψ K k) 4 b b = momStar mat tr σ φ ψ K b := fun b hb =>
    pg_star4_eq mat tr σ φ ψ hb
  have hZ := zG_frozen mat tr σ φ ψ hk _ h4
  have hT := thetaStar_frozen mat tr σ φ ψ k hk
  refine ⟨fun c => ?_, fun f L p hf ε hε => ?_⟩
  · obtain ⟨L, p, h⟩ := (locPL_stGM mat tr σ _ hφF k (thetaStarG mat tr σ φ ψ K k) c 0).pl_at
    refine ⟨L, p, fun u v => ?_⟩
    have := h u v
    rw [← hZ]
    exact this
  · have h := netsorGenM_master_deg mat tr σ hφF hψ hk hOK f L p hf ε hε
    rw [hT, hZ] at h
    exact h

theorem good_frozen (hψ : JointPL ψ) {K : ℕ}
    (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c)) {k : ℕ} (hk : k ≤ K) :
    Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) :=
  good_frozen_of_jointPL mat tr σ hψ (jointPL_phiFrozen mat tr σ hφS) hk

/-! ### Closeness to the frozen program -/

/-- **The program stays close to its frozen program** when, along the frozen program's arrays, the inputs are stable
    and the moments have stable averages, and the frozen moment averages converge to the limit moments: every G-var
    column is close in mean square, and every moment converges. -/
theorem frozen_close {K : ℕ}
    (hψL : ∀ b ≤ K, CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws i)) / n) (momStar mat tr σ φ ψ K b))
    (hφS : ∀ k < K, StabAlong (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws) (φ k)
      (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, AvgStabAlong (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws) (ψ b)
      (fun c : Fin b => momStar mat tr σ φ ψ K c)) :
    (∀ c : Fin K, Stab.MsToZero (fun n Ws i =>
      gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws i c - gvarsT mat tr (xM σ φ ψ) n K Ws i c)) ∧
    ∀ b ≤ K, CvP (fun n => matsLaw M n) (fun n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b)
      (momStar mat tr σ φ ψ K b) := by
  -- the moments of P converge when its G-vars stay close to F's
  have hmom : ∀ k ≤ K, (∀ c : Fin k, Stab.MsToZero (fun n Ws i =>
        gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i c - gvarsT mat tr (xM σ φ ψ) n k Ws i c)) →
      ∀ b ≤ k, CvP (fun n => matsLaw M n) (fun n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) b)
        (momStar mat tr σ φ ψ K b) := by
    intro k hk hcols b
    induction b using Nat.strong_induction_on with
    | _ b ih =>
    intro hb
    have hrP : ∀ n (Ws : Idx M n → ℝ), (fun i (c : Fin b) => gvarsT mat tr (xM σ φ ψ) n k Ws i (Fin.castLE hb c))
        = gvarsT mat tr (xM σ φ ψ) n b Ws := fun n Ws => gvarsT_restrictD mat tr (xM σ φ ψ) hb Ws
    have hrF : ∀ n (Ws : Idx M n → ℝ), (fun i (c : Fin b) => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i (Fin.castLE hb c))
        = gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws := fun n Ws => gvarsT_restrictD mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) hb Ws
    have colsb : ∀ c : Fin b, Stab.MsToZero (fun n Ws i =>
        gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws i c - gvarsT mat tr (xM σ φ ψ) n b Ws i c) := by
      intro c
      have he : (fun n (Ws : Idx M n → ℝ) i => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws i c - gvarsT mat tr (xM σ φ ψ) n b Ws i c)
          = fun n Ws i => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws i (Fin.castLE hb c) - gvarsT mat tr (xM σ φ ψ) n k Ws i (Fin.castLE hb c) := by
        funext n Ws i
        rw [← congrFun (congrFun (hrF n Ws) i) c, ← congrFun (congrFun (hrP n Ws) i) c]
      rw [he]
      exact hcols _
    have hm : ∀ c : Fin b, CvP (fun n => matsLaw M n) (fun n Ws => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) c)
        (momStar mat tr σ φ ψ K c) := fun c => ih c c.isLt (c.isLt.le.trans hb)
    have hA := hψS b (hb.trans hk) (fun n Ws => gvarsT mat tr (xM σ φ ψ) n b Ws)
      (fun n Ws (c : Fin b) => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) c) colsb hm
    refine CvP.congr_lim (zero_add _) (CvP.congr (fun n Ws => ?_) (hA.add (hψL b (hb.trans hk))))
    rw [sub_add_cancel, momF_eq, dif_pos hb]
    congr 1
    refine sum_congr rfl fun i _ => ?_
    rw [← congrFun (hrP n Ws) i]
  -- stability: every G-var of P stays close to F's
  have hcl := Stab.gvars_msClose' mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) (xM σ φ ψ) K (fun k hk hs => by
    have cols := Stab.cols_restrict mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) (xM σ φ ψ) hk.le hs
    have hm := hmom k hk.le cols
    have h := hφS k hk (fun n Ws => gvarsT mat tr (xM σ φ ψ) n k Ws)
      (fun n Ws (c : Fin k) => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) c) cols (fun c => hm c c.isLt.le)
    refine Stab.msToZero_of_le (c := σ k ^ 2) (fun n Ws => le_of_eq ?_) h
    unfold Stab.ms
    rw [mul_div_assoc', mul_sum]
    congr 1
    refine sum_congr rfl fun j _ => ?_
    have e1 : GenX.xin (xM σ (phiFrozen mat tr σ φ ψ K) ψ) (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k j
        = σ k * φ k (fun c : Fin k => momStar mat tr σ φ ψ K c) (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws j) := by
      rw [xin_xM σ _ ψ _ le_rfl j]
      simp only [phiFrozen, if_pos hk]
      rfl
    have e2 : GenX.xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k j
        = σ k * φ k (fun c : Fin k => momF ψ (gvarsT mat tr (xM σ φ ψ) n k Ws) c) (gvarsT mat tr (xM σ φ ψ) n k Ws j) := by
      rw [xin_xM σ φ ψ _ le_rfl j]
      rfl
    show (GenX.xin (xM σ (phiFrozen mat tr σ φ ψ K) ψ) (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws) k - GenX.xin (xM σ φ ψ) (gvarsT mat tr (xM σ φ ψ) n k Ws) k) j ^ 2 = _
    rw [Pi.sub_apply, e1, e2]
    ring)
  exact ⟨hcl, fun b hb => hmom K le_rfl hcl b hb⟩

/-- The frozen moment averages converge to the limit moments when the frozen arrays are good and the moment
    integrands are pseudo-Lipschitz at the limit moments. -/
lemma frozen_mom_lln {K b : ℕ}
    (hG : Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws)
      (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b)))
    (hψ : Plx (ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c))) :
    CvP (fun n => matsLaw M n) (fun n Ws => (∑ i, ψ b (fun c : Fin b => momStar mat tr σ φ ψ K c)
      (gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n b Ws i)) / n) (momStar mat tr σ φ ψ K b) := by
  refine CvP.congr_lim ?_ (hG.cvp hψ)
  show _ = ∫ ξ, ψ b (fun c : Fin b => pg (thetaStarG mat tr σ φ ψ K b) 4 c c)
    (zG mat tr σ φ b (thetaStarG mat tr σ φ ψ K b) ξ) ∂(stdPi b)
  congr 1
  funext ξ
  congr 2
  funext c
  exact (pg_star4_eq mat tr σ φ ψ c.isLt).symm

/-! ### The main theorem -/

/-- **Master theorem for NETSOR⊤+ with mean-square stable nonlinearities, no rank hypothesis.** Test functions of
    degree 1 (pseudo-Lipschitz with p = 1) and every moment. -/
theorem netsorGenM_master_frozen (hψ : JointPL ψ) {K : ℕ}
    (hφS : ∀ k < K, MsStab (φ k) (fun c : Fin k => momStar mat tr σ φ ψ K c))
    (hψS : ∀ b ≤ K, AvgStab (ψ b) (fun c : Fin b => momStar mat tr σ φ ψ K c)) :
    (∀ (f : (Fin K → ℝ) → ℝ) (L : ℝ), PseudoLipschitz f L 1 → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |(∑ i, f (gvarsT mat tr (xM σ φ ψ) n K Ws i)) / n
          - ∫ ξ, f (zG mat tr σ φ K (thetaStarG mat tr σ φ ψ K K) ξ) ∂(stdPi K)|}) atTop (𝓝 0)) ∧
    (∀ b ≤ K, ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n => matsLaw M n {Ws | ε ≤ |momF ψ (gvarsT mat tr (xM σ φ ψ) n K Ws) b
          - momStar mat tr σ φ ψ K b|}) atTop (𝓝 0)) := by
  have hGood : ∀ k ≤ K, Good (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n k Ws)
      (zG mat tr σ φ k (thetaStarG mat tr σ φ ψ K k)) := fun k hk => good_frozen mat tr σ hψ hφS hk
  obtain ⟨hcl, hmom⟩ := frozen_close mat tr σ
    (fun b hb => frozen_mom_lln mat tr σ (hGood b hb) (LocPL.of_pl (hψS b hb).1.choose_spec.choose_spec))
    (fun k hk => (hφS k hk).2 _ _ (hGood k hk.le)) (fun b hb => (hψS b hb).2 _ _ (hGood b hb))
  refine ⟨fun f L hf ε hε => ?_, fun b hb ε hε => hmom b hb ε hε⟩
  have h2 := (hGood K le_rfl).2 (fun u => ‖u‖ ^ 2) 1 1 Stab.pseudoLipschitz_normSq
  exact Stab.avg_limit_transfer (fun n Ws => gvarsT mat tr (xM σ (phiFrozen mat tr σ φ ψ K) ψ) n K Ws) (fun n Ws => gvarsT mat tr (xM σ φ ψ) n K Ws) hcl
    _ h2 hf _ ((hGood K le_rfl).2 f L 1 hf) ε hε

end TensorEngine.Programs.GenX
