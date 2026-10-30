/- The rectangular-class Ż theorem (end-goal statements; task 33). Objects: `RectZdot/Defs.lean` (the class-level
   quantities of a block program's embedded limit) and `RectZdot/Ray.lean` (dimension-class programs of arbitrary class
   sizes). Proof plan: the task's plan file; each `sorry` is a work package.

   A use k (an instruction index) of the dense matrix w ((m dO) × (m dI), executed with the factor κ = 1/√(m dI) in both
   orientations) and the earlier uses t of w in the other orientation. In the embedded limit the Ż term of channel a of
   k is `bZdot`: the embedded row map's Ż terms (the third sum of `newG`) summed over the input channels b, i.e. the Ż of
   the Gram-Schmidt residual of k's input, not the whole coherent part (which also carries the earlier same-class uses'
   Ż terms through the Cholesky factor). The theorems:
   * `rect_res_channel`: the embedded Gram-Schmidt residual of the pair (k; a, b) is the channel-b residual of the block
     input divided by √(dI w), whatever the output channel a;
   * `rect_zdot_coef` (goal 1): the Ż term of channel a is Σ_t bZdotC_t(a) D_t(a) over the earlier opposite uses, with
     the per-channel directions D (`bDir`), and bZdotC_t(a) is the class-filtered Gaussian projection coefficient
     Σ_b E[ξ_(t; b, a) res_k(b)] / √(dI w);
   * `rect_zdot_class`, `rect_class_gs` (goals 1, 2): the class-normalised Gram-Schmidt recursion: the Ż term is
     Σ_t c_t D^C_t(a) with the class-normalised directions D^C_t (orthonormal for (1/outD) Σ_a E) and
     c_t = Σ_b E[ξ^C_t(b) res_k(b)] / √(dI outD) = (inD / √(dI outD)) · avg_b E[ξ^C_t(b) res_k(b)], ξ^C(b) the
     standardised class Gaussians;
   * `rect_zdot_bessel`, `rect_zdot_gain` (goal 2): ρ-weighted Bessel; per coordinate, at fixed block sizes,
     (1/outD) Σ_a E Ż(a)² <= (inD / dI) (inD / outD) (1/inD) Σ_b built(b), i.e. κ² n_in (n_in / n_out) for the op's fans;
   * `rect_zdot_gia`, `rect_zdot_gia_all` (goal 2): nothing is built through the transpose for a residual that does not
     depend on the opposite uses' Gaussians (no differentiability);
   * `rect_zdot_witness`: two classes dO, dI (any, dO ≠ dI allowed), coefficient 1, Ż term = the transposed input,
     Bessel with equality, observable limit dO (gradient independence predicts 0);
   * `rect_zdot_profile`, `rect_zdot_two_uses`: channel-dependent inputs (per-channel Grams differ), the class
     normalisation and the recursion across two correlated opposite uses, with explicit coefficients and limits;
   * `rect_ray_witness` (goal 3): the class-level coefficient on ANY sizes n_O(n) / n_I(n) → ρ > 0 (irrational,
     inexact): exact adjoint identity and limit ρ E[ξ act(ξ)];
   * `class_ray_transfer` (goal 3): dimension-class programs with sizes n_c = d_c m + o(m) converge to the block limit;
     `class_ray_transfer_real` (goal 3, bounded Lipschitz nonlinearities and test functions): any real ratios ρ_c > 0,
     the limit is the limit of the rational block limits;
   * `class_ray_witness`, `class_ray_witness_block` (goal 3): a dimension-class program at any sizes n_c(N) / N → ρ_c
     with the nonzero, ratio-dependent limit ρ_0 / ρ_1, and its block limit d_0 / d_1 (the transfer's limit object). -/
import TensorEngine.Proofs.Blocks.RectZdot.Defs
import TensorEngine.Proofs.Blocks.RectZdot.Ray

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Blocks

open Programs Programs.GenX
open Limits (PseudoLipschitz)

variable {D : ℕ} (S : Spec D)

/-- **The pair residual is the channel residual.** The embedded limit Gram-Schmidt residual of the pair (k; a, b) is
    res_k(b) / √(dI w) for every output channel a (the class of (k; a, b) is the copy of k's class at channel b). -/
theorem rect_res_channel (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (a : Fin (S.outD k))
    (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) :
    resStar (eMat S) (eTr S) (eσ S) (eφ S) (eψ S) (K * (D * D)) (eIdx k (S.chO k a) (S.chI k b))
        (fun i => ξ (Fin.castLE (eIdx_lt hk _ _).le i))
      = bRes S K k (S.chI k b) ξ / Real.sqrt (S.dI (S.mat k)) := by
  sorry

/-- **Goal 1: the block Ż coefficient is the class-filtered Gaussian projection coefficient.** The opposite class of
    (k; a, b) is exactly the pairs (t; b, a) and their directions are the channel-a directions of t's class, so the Ż
    term of channel a of k is Σ_t bZdotC_t(a) · D_t(a) over the earlier opposite uses (`bDir`, no nondegeneracy); the
    coefficient summed over the input channels b is (1/√(dI w)) Σ_b E[ξ_(t; b, a) res_k(b)]. -/
theorem rect_zdot_coef (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) (a : Fin (S.outD k)) :
    (∀ ξ : Fin (K * (D * D)) → ℝ, bZdot S K k (S.chO k a) ξ
      = ∑ t : Fin k, if OppUse S t k then bZdotC S K k t (S.chO k a) * bDir S K (S.chO k a) ξ t else 0) ∧
    ∀ t : ℕ, t < k → OppUse S t k →
      bZdotC S K k t (S.chO k a)
        = (∑ b : Fin (S.inD k), bProj S K k t (S.chO k a) (S.chI k b)) / Real.sqrt (S.dI (S.mat k)) := by
  sorry

/-- **Goals 1-2: the class-normalised Gram-Schmidt recursion.** If the inputs of the earlier opposite uses are linearly
    independent for the class-normalised product (nonzero `cChol` pivots; per-channel pivots may vanish, e.g. a channel
    with zero input), the Ż term of channel a of k is Σ_t c_t D^C_t(a) (`cZdotC`, `cDir`): the same coefficients for
    every channel a, c_t = (1/√(dI w · outD k)) Σ_b E[ξ^C_t(b) res_k(b)] = (inD / √(dI w · outD k)) avg_b E[ξ^C_t(b) res_k(b)]. -/
theorem rect_zdot_class (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hpiv : ∀ t < k, OppUse S t k → cChol S K k t t ≠ 0) :
    ∀ (a : Fin (S.outD k)) (ξ : Fin (K * (D * D)) → ℝ), bZdot S K k (S.chO k a) ξ
      = ∑ t : Fin k, if OppUse S t k then cZdotC S K k t * cDir S K k (S.chO k a) ξ t else 0 := by
  sorry

/-- **The class-normalised recursion is a Gram-Schmidt recursion** (no nondegeneracy): the directions D^C are
    orthonormal for (1/outD) Σ_a E, and the class Gaussians ξ^C(b) (`cXi`) standard and uncorrelated at every input
    channel b, except that a use with a zero class pivot has a zero direction and a zero Gaussian. -/
theorem rect_class_gs (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) :
    (∀ t u : Fin k, OppUse S t k → OppUse S u k →
      (∑ a : Fin (S.outD k), ∫ ξ, cDir S K k (S.chO k a) ξ t * cDir S K k (S.chO k a) ξ u ∂(stdPi (K * (D * D))))
          / S.outD k = if t = u ∧ cChol S K k t t ≠ 0 then 1 else 0) ∧
    (∀ (b : Fin (S.inD k)) (t u : Fin k), OppUse S t k → OppUse S u k →
      ∫ ξ, cXi S K k (S.chI k b) ξ t * cXi S K k (S.chI k b) ξ u ∂(stdPi (K * (D * D)))
        = if t = u ∧ cChol S K k t t ≠ 0 then 1 else 0) := by
  sorry

/-- **Goal 2: ρ-weighted Bessel (no nondegeneracy).** The class-filtered projection of each channel's residual is no
    larger than the residual, and the block Ż coefficients, squared and summed over the outD output channels, are at
    most inD / dI w times the built parts summed over the inD input channels. -/
theorem rect_zdot_bessel (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) :
    (∀ b : Fin (S.inD k), bBuilt S K k (S.chI k b) ≤ ∫ ξ, bRes S K k (S.chI k b) ξ ^ 2 ∂(stdPi (K * (D * D)))) ∧
    ∑ a : Fin (S.outD k), ∑ t : Fin k, (if OppUse S t k then bZdotC S K k t (S.chO k a) ^ 2 else 0)
      ≤ (S.inD k : ℝ) / S.dI (S.mat k) * ∑ b : Fin (S.inD k), bBuilt S K k (S.chI k b) := by
  sorry

/-- **The coherent gain at a fixed ratio** (no nondegeneracy). The Ż term's second moment is the sum of the squared block
    coefficients over the uses with a nonzero channel pivot, and per channel it is at most (inD / dI w) (inD / outD)
    times the built part's per-channel second moment. The dependence on the class ratio is explicit: with the op's factor
    κ = 1/√(m dI w), fan-in n_in = m inD and fan-out n_out = m outD the constant is κ² n_in · (n_in / n_out) at every
    width m (coherent RMS gain κ √n_in √(n_in / n_out) against the CLT gain κ √n_in). This is a statement at fixed block
    sizes: it gives the coherent gain as a function of the ratio, not an exponent for fans growing at different rates
    (that reading is `propagation_split`'s finite-width bound). -/
theorem rect_zdot_gain (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K) :
    ∑ a : Fin (S.outD k), ∫ ξ, bZdot S K k (S.chO k a) ξ ^ 2 ∂(stdPi (K * (D * D)))
        = ∑ a : Fin (S.outD k), ∑ t : Fin k,
            (if OppUse S t k ∧ bChol S K (S.chO k a) t t ≠ 0 then bZdotC S K k t (S.chO k a) ^ 2 else 0) ∧
    (∑ a : Fin (S.outD k), ∫ ξ, bZdot S K k (S.chO k a) ξ ^ 2 ∂(stdPi (K * (D * D)))) / S.outD k
      ≤ (S.inD k : ℝ) / S.dI (S.mat k) * ((S.inD k : ℝ) / S.outD k)
        * ((∑ b : Fin (S.inD k), bBuilt S K k (S.chI k b)) / S.inD k) := by
  sorry

/-- **Goal 2: gradient independence at a use.** If no channel's residual depends on the Gaussian coordinates of the pairs
    of the opposite use t, every pair coefficient on t vanishes (no differentiability needed). -/
theorem rect_zdot_gia (hPL : BlockPL S) (hlab : LabInj S) {K k t : ℕ} (hk : k < K) (htk : t < k)
    (ht : OppUse S t k)
    (hind : ∀ (a : Fin (S.outD k)) (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) (x : ℝ),
      bRes S K k (S.chI k b) (updAt ξ (eIdx t (S.chI k b) (S.chO k a)) x) = bRes S K k (S.chI k b) ξ) :
    ∀ (a : Fin (S.outD k)) (b : Fin (S.inD k)),
      eZdotC S K (eIdx k (S.chO k a) (S.chI k b)) (eIdx t (S.chI k b) (S.chO k a)) = 0 := by
  sorry

/-- Gradient independence for all opposite uses: the Ż term of every channel is identically 0. -/
theorem rect_zdot_gia_all (hPL : BlockPL S) (hlab : LabInj S) {K k : ℕ} (hk : k < K)
    (hind : ∀ t < k, OppUse S t k → ∀ (a : Fin (S.outD k)) (b : Fin (S.inD k)) (ξ : Fin (K * (D * D)) → ℝ) (x : ℝ),
      bRes S K k (S.chI k b) (updAt ξ (eIdx t (S.chI k b) (S.chO k a)) x) = bRes S K k (S.chI k b) ξ) :
    ∀ (a : Fin (S.outD k)) (ξ : Fin (K * (D * D)) → ℝ), bZdot S K k (S.chO k a) ξ = 0 := by
  sorry

/-- **The rectangular witness** (`rzSpec`: W used transposed on the constant 1, then forward on its output; block sizes
    dO, dI ≥ 1, any ratio). Every hypothesis of the theorems above holds (the class pivot is 1); the class coefficient is
    1 and the Ż term of every output channel is exactly the transposed input 1; the residual is wholly built
    (Σ_b built = Σ_b E res² = dO), so `rect_zdot_gain` holds with equality; and the limit of the forward output summed
    over its dO channels is dO (gradient independence predicts 0). -/
theorem rect_zdot_witness (dO dI : ℕ) (hO : 0 < dO) (hI : 0 < dI) :
    BlockPL (rzSpec dO dI hO) ∧ BlockMomentFree (rzSpec dO dI hO) ∧ LabInj (rzSpec dO dI hO) ∧
    cChol (rzSpec dO dI hO) 2 1 0 0 = 1 ∧ (rzSpec dO dI hO).outD 1 = dO ∧ (rzSpec dO dI hO).inD 1 = dI ∧
    cZdotC (rzSpec dO dI hO) 2 1 0 = 1 ∧
    (∀ (a : Fin ((rzSpec dO dI hO).outD 1)) (ξ : Fin (2 * ((dO + dI) * (dO + dI))) → ℝ),
      bZdot (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chO 1 a) ξ = 1) ∧
    ∑ b : Fin ((rzSpec dO dI hO).inD 1), bBuilt (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b) = dO ∧
    ∑ b : Fin ((rzSpec dO dI hO).inD 1),
      ∫ ξ, bRes (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b) ξ ^ 2 ∂(stdPi (2 * ((dO + dI) * (dO + dI)))) = dO ∧
    (∑ a : Fin ((rzSpec dO dI hO).outD 1), ∫ ξ, bZdot (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chO 1 a) ξ ^ 2
        ∂(stdPi (2 * ((dO + dI) * (dO + dI))))) / dO
      = (dI : ℝ) / dI * ((dI : ℝ) / dO)
        * ((∑ b : Fin ((rzSpec dO dI hO).inD 1), bBuilt (rzSpec dO dI hO) 2 1 ((rzSpec dO dI hO).chI 1 b)) / dI) ∧
    blockLimit (rzSpec dO dI hO) 2
      (fun r => ∑ a : Fin ((rzSpec dO dI hO).outD 1), r 1 ((rzSpec dO dI hO).chO 1 a)) = dO := by
  sorry

/-- **Non-exchangeable channels** (`prSpec`: dO = 2, any dI ≥ 1, the transposed use's input has the channel profile
    c = (1, 2)). The per-channel pivots differ (1 and 2), the class-normalised pivot is √((1 + 4)/2) and the class
    coefficient √(5/2); the Ż term of channel a is exactly c_a (one coefficient for both channels), and the limit of
    channel a of the forward output is c_a. -/
theorem rect_zdot_profile (dI : ℕ) (hI : 0 < dI) :
    BlockPL (prSpec dI) ∧ BlockMomentFree (prSpec dI) ∧ LabInj (prSpec dI) ∧ (prSpec dI).outD 1 = 2 ∧
    (∀ (a : Fin ((prSpec dI).outD 1)) (ξ : Fin (2 * ((2 + dI) * (2 + dI))) → ℝ),
      bInp (prSpec dI) 2 0 ((prSpec dI).chO 1 a) ξ = prc a) ∧
    bChol (prSpec dI) 2 ⟨0, by omega⟩ 0 0 = 1 ∧ bChol (prSpec dI) 2 ⟨1, by omega⟩ 0 0 = 2 ∧
    cChol (prSpec dI) 2 1 0 0 = Real.sqrt (5 / 2) ∧ cZdotC (prSpec dI) 2 1 0 = Real.sqrt (5 / 2) ∧
    (∀ (a : Fin ((prSpec dI).outD 1)) (ξ : Fin (2 * ((2 + dI) * (2 + dI))) → ℝ),
      bZdot (prSpec dI) 2 1 ((prSpec dI).chO 1 a) ξ = prc a) ∧
    ∀ a : Fin ((prSpec dI).outD 1), blockLimit (prSpec dI) 2 (fun r => r 1 ((prSpec dI).chO 1 a)) = prc a := by
  sorry

/-- **The recursion across two correlated opposite uses** (`pr2Spec`: Wᵀ c, then Wᵀ (g + c) with g = V 1/√m iid N(0, 1)
    per channel, then W forward on their sum). Class-normalised Gram [[5/2, 5/2], [5/2, 7/2]], Cholesky
    [[√(5/2), 0], [√(5/2), 1]], coefficients (√10, 1); the Ż term of channel a is ỹ_1(a) + ỹ_2(a) = 2 c_a + g_a, and the
    limit of channel a of the forward output is 2 c_a. -/
theorem rect_zdot_two_uses (dI : ℕ) (hI : 0 < dI) :
    BlockPL (pr2Spec dI) ∧ BlockMomentFree (pr2Spec dI) ∧ LabInj (pr2Spec dI) ∧ (pr2Spec dI).outD 3 = 2 ∧
    cChol (pr2Spec dI) 4 3 1 1 = Real.sqrt (5 / 2) ∧ cChol (pr2Spec dI) 4 3 2 1 = Real.sqrt (5 / 2) ∧
    cChol (pr2Spec dI) 4 3 2 2 = 1 ∧ cZdotC (pr2Spec dI) 4 3 1 = Real.sqrt 10 ∧ cZdotC (pr2Spec dI) 4 3 2 = 1 ∧
    (∀ (a : Fin ((pr2Spec dI).outD 3)) (ξ : Fin (4 * ((2 + dI) * (2 + dI))) → ℝ),
      bZdot (pr2Spec dI) 4 3 ((pr2Spec dI).chO 3 a) ξ
        = bInp (pr2Spec dI) 4 1 ((pr2Spec dI).chO 3 a) ξ + bInp (pr2Spec dI) 4 2 ((pr2Spec dI).chO 3 a) ξ) ∧
    ∀ a : Fin ((pr2Spec dI).outD 3),
      blockLimit (pr2Spec dI) 4 (fun r => r 3 ((pr2Spec dI).chO 3 a)) = 2 * prc a := by
  sorry

/-! ### Goal 3: arbitrary class sizes -/

/-- **The class-level Ż coefficient on any ray.** U an n_O × n_I matrix of iid N(0, 1) entries, used forward on 1
    (g1 = U 1/√n_I) and transposed on act(g1) (g2 = Uᵀ act(g1)/√n_I). Exactly, the mean of g2 over its n_I coordinates is
    (n_O / n_I) times the mean of act(g1) g1 over the n_O coordinates of g1; for ANY sizes with n_I → ∞ and
    n_O / n_I → ρ > 0 (inexact, ρ irrational allowed) it converges in probability to ρ E[ξ act(ξ)] (= ρ E[act'] by
    Stein; ρ for the identity). -/
theorem rect_ray_witness (nO nI : ℕ → ℕ) (ρ : ℝ) (hρ : 0 < ρ) (hI : Tendsto nI atTop atTop)
    (hr : Tendsto (fun n => (nO n : ℝ) / nI n) atTop (𝓝 ρ)) (act : ℝ → ℝ) (Ca : ℝ) (hCa : 0 ≤ Ca)
    (ha : ∀ x y, |act x - act y| ≤ Ca * |x - y|) :
    (∀ n (U : Fin (nO n) → Fin (nI n) → ℝ),
      (∑ j, Ops.linearT (1 / Real.sqrt (nI n)) U
          (fun i => act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)) j) / nI n
        = (nO n : ℝ) / nI n * ((∑ i, act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)
            * Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i) / nO n)) ∧
    ∀ ε : ℝ, 0 < ε → Tendsto (fun n => Limits.weightLaw (nO n) (nI n)
      {U | ε ≤ |(∑ j, Ops.linearT (1 / Real.sqrt (nI n)) U
          (fun i => act (Ops.linear (1 / Real.sqrt (nI n)) U (fun _ => 1) i)) j) / nI n
        - ρ * ∫ x, act x * x ∂(gaussianReal 0 1)|}) atTop (𝓝 0) := by
  sorry

/-- **Transfer to inexact class sizes.** A dimension-class program with Lipschitz nonlinearities, run at class sizes
    n_c(N) = d_c m(N) + o(m(N)) (m(N) → ∞): the class-c average of any pseudo-Lipschitz (degree 1) test function converges
    in probability to the limit of the block program of exact sizes d_c m (`toBlock`, `classTest`). -/
theorem class_ray_transfer (P : CSpec) {D : ℕ} (d : Fin P.C → ℕ) (hD : 0 < D) (hdD : ∀ c, d c ≤ D)
    (hd : ∀ c, 0 < d c) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (n : ℕ → Fin P.C → ℕ) (m : ℕ → ℕ) (hm : Tendsto m atTop atTop)
    (hn : ∀ c, Tendsto (fun N => ((n N c : ℝ) - d c * m N) / m N) atTop (𝓝 0))
    (K : ℕ) (c : Fin P.C) (f : (Fin K → ℝ) → ℝ) (L : ℝ) (hf : PseudoLipschitz f L 1) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun N => cLaw P (n N)
      {W | ε ≤ |cAvg P (n N) W K c f - blockLimit (toBlock P d hD hdD) K (classTest P d hdD c f)|})
      atTop (𝓝 0) := by
  sorry

/-- **Transfer to real class ratios** (bounded Lipschitz nonlinearities, bounded Lipschitz test functions). For class
    sizes with n_c(N) / N → ρ_c > 0 (any reals) the class-c average converges in probability to a deterministic L, and
    L is the limit of the block limits of every rational approximation d_c(j) / q(j) → ρ_c. -/
theorem class_ray_transfer_real (P : CSpec) (hφ : ∀ k, ∃ L : NNReal, LipschitzWith L (P.φ k))
    (hφb : ∀ k, ∃ B : ℝ, ∀ u, |P.φ k u| ≤ B) (n : ℕ → Fin P.C → ℕ) (ρ : Fin P.C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun N => (n N c : ℝ) / N) atTop (𝓝 (ρ c))) (K : ℕ) (c : Fin P.C)
    (f : (Fin K → ℝ) → ℝ) (Lf : NNReal) (hf : LipschitzWith Lf f) (hfb : ∃ B : ℝ, ∀ u, |f u| ≤ B) :
    ∃ L : ℝ, (∀ ε : ℝ, 0 < ε →
        Tendsto (fun N => cLaw P (n N) {W | ε ≤ |cAvg P (n N) W K c f - L|}) atTop (𝓝 0)) ∧
      ∀ (D : ℕ → ℕ) (d : ℕ → Fin P.C → ℕ) (q : ℕ → ℕ) (hD : ∀ j, 0 < D j) (hdD : ∀ j c, d j c ≤ D j),
        (∀ c, Tendsto (fun j => (d j c : ℝ) / q j) atTop (𝓝 (ρ c))) →
        Tendsto (fun j => blockLimit (toBlock P (d j) (hD j) (hdD j)) K (classTest P (d j) (hdD j) c f))
          atTop (𝓝 L) := by
  sorry

/-- **Goal-3 witness on any sizes** (`rayP`: W ((n_0 × n_1), class 1 → class 0) forward on 1, then transposed on its
    output). Exactly, the class-1 mean of vector 1 is (n_0 / n_1) times the class-0 mean square of vector 0; for ANY sizes
    with n_c(N) / N → ρ_c > 0 (inexact, irrational allowed) it converges in probability to ρ_0 / ρ_1, nonzero and
    ratio-dependent. This program has an unbounded nonlinearity (vector 0 passed on unchanged) and test function, so it
    is outside `class_ray_transfer_real`; for rational ratios it is an instance of `class_ray_transfer`
    (`class_ray_witness_block`). -/
theorem class_ray_witness (n : ℕ → Fin rayP.C → ℕ) (ρ : Fin rayP.C → ℝ) (hρ : ∀ c, 0 < ρ c)
    (hn : ∀ c, Tendsto (fun N => (n N c : ℝ) / N) atTop (𝓝 (ρ c))) :
    (∀ N (W : CIdx rayP (n N) → ℝ), cAvg rayP (n N) W 2 1 (fun r => r 1)
      = (n N 0 : ℝ) / n N 1 * ((∑ i : Fin (n N 0), cvars rayP (n N) W 2 0 i ^ 2) / n N 0)) ∧
    ∀ ε : ℝ, 0 < ε → Tendsto (fun N => cLaw rayP (n N)
      {W | ε ≤ |cAvg rayP (n N) W 2 1 (fun r => r 1) - ρ 0 / ρ 1|}) atTop (𝓝 0) := by
  sorry

/-- The limit object of `class_ray_transfer` for the witness: the block program of `rayP` at exact block sizes d has
    the class-1 limit d_0 / d_1 (so the transfer theorem's limit is nondegenerate and carries the ratio). -/
theorem class_ray_witness_block (d : Fin rayP.C → ℕ) (hd : ∀ c, 0 < d c) {D : ℕ} (hD : 0 < D)
    (hdD : ∀ c, d c ≤ D) :
    blockLimit (toBlock rayP d hD hdD) 2 (classTest rayP d hdD 1 (fun r : Fin 2 → ℝ => r 1)) = (d 0 : ℝ) / d 1 := by
  sorry

end TensorEngine.Blocks
