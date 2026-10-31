/- NETSOR⊤+ without rank stability: factoring a moment coefficient out of one use.

   If σ_u φ_u(m; v) = c(m_(<u)) ω(m; v), the program P′ with σ′_u = 1, φ′_u = ω, whose later φ and all ψ read the
   G-var u multiplied by c(m_(<u)) (`rewritePhi`, `rewritePsi`), has the same moments and the same executed G-vars
   off column u, while column u of P is c(m_(<u)) times that of P′, at every width (`gvarsT_rewrite`). The
   nonlinearities of P′ are jointly pseudo-Lipschitz when those of P are (`jointPL_rewritePsi`,
   `jointPL_rewritePhi`), and bounded moments of P′ give those of P (`momBdd_of_rewrite`): a use whose pivot is
   zero only through the factor c is a use whose factored input has a positive pivot. -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.OpsReal
import TensorEngine.Proofs.Programs.NoRank.Defs
import TensorEngine.Proofs.Programs.NoRank.PLMoments

open MeasureTheory ProbabilityTheory Filter Finset

noncomputable section

namespace TensorEngine.Programs.NoRank

open GenX (momF xM JointPL)
open Limits (PseudoLipschitz)

variable {M : ℕ} {n : ℕ} (u : ℕ) (c : (Fin u → ℝ) → ℝ)

/-- A row with coordinate u multiplied by c of the moments below u (the row unchanged below u). -/
def scaleAt {k : ℕ} (m v : Fin k → ℝ) : Fin k → ℝ := fun j =>
  if h : (j : ℕ) = u then
    c (fun b : Fin u => m ⟨b, by omega⟩) * v j
  else v j

lemma scaleAt_of_le {k : ℕ} (hk : k ≤ u) (m v : Fin k → ℝ) : scaleAt u c m v = v := by
  funext j
  have := j.isLt
  simp [scaleAt, show (j : ℕ) ≠ u by omega]

variable (ω φ ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

/-- ψ with every row read through `scaleAt`. -/
def rewritePsi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun k m v => ψ k m (scaleAt u c m v)

/-- φ with the rows read through `scaleAt`, except at u where it is ω. -/
def rewritePhi : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ :=
  fun k m v => if k = u then ω k m v else rewritePsi u c φ k m v

section R1

variable {ω φ ψ}

/-- Moments of P′ and P agree on arrays related by `scaleAt` (with the moments of P′). -/
lemma momF_rewrite {K : ℕ} (G G' : Fin n → Fin K → ℝ)
    (hA : ∀ i, G i = scaleAt u c (fun b : Fin K => momF (rewritePsi u c ψ) G' b) (G' i)) :
    ∀ b ≤ K, momF (rewritePsi u c ψ) G' b = momF ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro hb
  rw [GenX.momF_eq, GenX.momF_eq]
  simp only [hb, ↓reduceDIte]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  have h1 : (fun d : Fin b => momF (rewritePsi u c ψ) G' d) = fun d : Fin b => momF ψ G d :=
    funext fun d => ih d d.isLt (d.isLt.le.trans hb)
  have h2 : (fun d : Fin b => G i (Fin.castLE hb d)) = scaleAt u c (fun d : Fin b => momF ψ G d)
      (fun d => G' i (Fin.castLE hb d)) := by
    rw [← h1]
    funext d
    rw [hA i]
    rfl
  rw [h2]
  simp only [rewritePsi, h1]

/-- A use (forward or transposed) is homogeneous in its input. -/
lemma use_smul {m : ℕ} (b : Bool) (f : ℝ) (w : Fin m → Fin m → ℝ) (a : ℝ) (x : Fin m → ℝ) :
    (if b then Ops.linearT f w (fun j => a * x j) else Ops.linear f w (fun j => a * x j))
      = fun i => a * (if b then Ops.linearT f w x else Ops.linear f w x) i := by
  funext i
  cases b
  · simp only [Bool.false_eq_true, ↓reduceIte, Ops.linear_apply]
    rw [show ∑ j, w i j * (a * x j) = a * ∑ j, w i j * x j by
      rw [mul_sum]
      exact sum_congr rfl fun j _ => by ring]
    ring
  · simp only [↓reduceIte, Ops.linearT_apply]
    rw [show ∑ j, (a * x j) * w j i = a * ∑ j, x j * w j i by
      rw [mul_sum]
      exact sum_congr rfl fun j _ => by ring]
    ring

variable (mat : ℕ → Fin M) (tr : ℕ → Bool) {σ : ℕ → ℝ}

/-- The executed G-vars of P are those of P′ with column u multiplied by c of the moments below u. -/
lemma gvarsT_scaled (hu : ∀ m v, σ u * φ u m v = c m * ω u m v) (Ws : Idx M n → ℝ) (K : ℕ) (i : Fin n) :
    GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i = scaleAt u c (fun b : Fin K => momF (rewritePsi u c ψ)
      (GenX.gvarsT mat tr (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws) b)
      (GenX.gvarsT mat tr (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws i) := by
  induction K generalizing i with
  | zero =>
    funext j
    exact j.elim0
  | succ K ih =>
    set X' : GenX.InMap := xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)
    set G := GenX.gvarsT mat tr (xM σ φ ψ) n K Ws with hG
    set G' := GenX.gvarsT mat tr X' n K Ws with hG'
    have hM := momF_rewrite u c G G' ih
    set Y : (Fin n → ℝ) → Fin n → ℝ := fun x => if tr K then
      Ops.linearT (1 / Real.sqrt n) (blk Ws (mat K)) x else Ops.linear (1 / Real.sqrt n) (blk Ws (mat K)) x
      with hY
    have e1 : GenX.gvarsT mat tr (xM σ φ ψ) n (K + 1) Ws i
        = Fin.snoc (α := fun _ => ℝ) (G i) (Y (GenX.xin (xM σ φ ψ) G K) i) := rfl
    have e2 : GenX.gvarsT mat tr X' n (K + 1) Ws i
        = Fin.snoc (α := fun _ => ℝ) (G' i) (Y (GenX.xin X' G' K) i) := rfl
    have hmom : ∀ b ≤ K, momF (rewritePsi u c ψ) (GenX.gvarsT mat tr X' n (K + 1) Ws) b
        = momF (rewritePsi u c ψ) G' b := fun b hb =>
      GenX.momF_snoc (rewritePsi u c ψ) G' (fun i => Y (GenX.xin X' G' K) i) b hb
    rw [e1, e2]
    funext j
    refine Fin.lastCases ?_ (fun j => ?_) j
    · simp only [Fin.snoc_last, scaleAt, Fin.val_last]
      by_cases hK : K = u
      · subst hK
        have hv : ∀ r (d : Fin K), G r d = G' r d := fun r d => by
          simpa only [scaleAt_of_le K c le_rfl] using congrFun (ih r) d
        have hm : (fun b : Fin K => momF (rewritePsi K c ψ) G' b) = fun b : Fin K => momF ψ G b :=
          funext fun b => hM b b.isLt.le
        have hx : GenX.xin (xM σ φ ψ) G K = fun j => c (fun b : Fin K => momF ψ G b)
            * GenX.xin X' G' K j := by
          funext j
          rw [GenX.xin_xM σ φ ψ G le_rfl j, GenX.xin_xM _ _ _ G' le_rfl j, hu]
          rw [Function.update_self, one_mul]
          simp only [rewritePhi, ↓reduceIte, hm]
          congr 2
          funext d
          exact hv j d
        have hc : (fun b : Fin K => momF (rewritePsi K c ψ) (GenX.gvarsT mat tr X' n (K + 1) Ws) b)
            = fun b : Fin K => momF ψ G b := funext fun b => (hmom b b.isLt.le).trans (hM b b.isLt.le)
        rw [hx, hc]
        simp only [hY, use_smul, ↓reduceDIte]
      · simp only [hK, ↓reduceDIte]
        have hm : (fun b : Fin K => momF (rewritePsi u c ψ) G' b) = fun b : Fin K => momF ψ G b :=
          funext fun b => hM b b.isLt.le
        have hx : GenX.xin (xM σ φ ψ) G K = GenX.xin X' G' K := by
          funext j
          rw [GenX.xin_xM σ φ ψ G le_rfl j, GenX.xin_xM _ _ _ G' le_rfl j]
          simp only [Function.update_of_ne hK, rewritePhi, hK, ↓reduceIte, rewritePsi]
          have hv : (fun d : Fin K => G j (Fin.castLE le_rfl d))
              = scaleAt u c (fun b : Fin K => momF (rewritePsi u c ψ) G' b)
                (fun d => G' j (Fin.castLE le_rfl d)) := ih j
          rw [hv, hm]
        rw [hx]
    · have h1 := congrFun (ih i) j
      simp only [Fin.snoc_castSucc, scaleAt, Fin.val_castSucc] at h1 ⊢
      by_cases h : (j : ℕ) = u
      · simp only [h, ↓reduceDIte] at h1 ⊢
        rw [h1]
        congr 2
        funext b
        exact (hmom b (by omega)).symm
      · simpa only [h, ↓reduceDIte] using h1

/-- **Factoring out the coefficient (R1).** Moments of P and P′ agree, the executed G-vars agree off column u, and
    column u of P is c(m_(<u)) times that of P′, for every width and every weights. -/
theorem gvarsT_rewrite (hu : ∀ m v, σ u * φ u m v = c m * ω u m v) (Ws : Idx M n → ℝ) (K : ℕ) :
    (∀ b ≤ K, momF (rewritePsi u c ψ)
      (GenX.gvarsT mat tr (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws) b
        = momF ψ (GenX.gvarsT mat tr (xM σ φ ψ) n K Ws) b) ∧
    (∀ (i : Fin n) (s : Fin K), (s : ℕ) ≠ u → GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i s
      = GenX.gvarsT mat tr (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws i s) ∧
    ∀ (i : Fin n) (s : Fin K), (s : ℕ) = u → GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i s
      = c (fun b : Fin u => momF ψ (GenX.gvarsT mat tr (xM σ φ ψ) n K Ws) b) *
        GenX.gvarsT mat tr (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws i s := by
  have hA := gvarsT_scaled (ψ := ψ) u c mat tr hu Ws K
  have hM := momF_rewrite u c _ _ hA
  refine ⟨hM, fun i s hs => ?_, fun i s hs => ?_⟩
  · rw [hA i]
    simp [scaleAt, hs]
  · rw [hA i]
    simp only [scaleAt, hs, ↓reduceDIte]
    congr 2
    funext b
    exact hM b (by omega)

end R1

section R3

lemma norm_scaleAt_le {k : ℕ} (f : ℕ → ℝ) (v : Fin k → ℝ) :
    ‖scaleAt u c (fun b : Fin k => f b) v‖ ≤ (1 + |c (fun b : Fin u => f b)|) * ‖v‖ := by
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
  have hj : ‖v j‖ ≤ ‖v‖ := norm_le_pi_norm v j
  simp only [scaleAt]
  split_ifs
  · change ‖c (fun b : Fin u => f b) * v j‖ ≤ _
    rw [norm_mul, Real.norm_eq_abs]
    nlinarith [abs_nonneg (c (fun b : Fin u => f b)), norm_nonneg (v j)]
  · nlinarith [mul_nonneg (abs_nonneg (c (fun b : Fin u => f b))) (norm_nonneg v)]

end R3

section R2

/-- A pseudo-Lipschitz function composed with a map of polynomially bounded size and polynomial Lipschitz
    constant is pseudo-Lipschitz. -/
lemma pseudoLipschitz_comp {N : ℕ} {F : (Fin N → ℝ) → ℝ} {L : ℝ} {p : ℕ} (hF : PseudoLipschitz F L p)
    (S : (Fin N → ℝ) → Fin N → ℝ) {A B : ℝ} {s t : ℕ} (hA : 0 ≤ A)
    (h1 : ∀ v, ‖S v‖ ≤ A * (1 + ‖v‖) ^ s)
    (h2 : ∀ v v', ‖S v - S v'‖ ≤ B * (1 + ‖v‖ + ‖v'‖) ^ t * ‖v - v'‖) :
    PseudoLipschitz (fun v => F (S v)) (|L| * (1 + 2 * A) ^ p * B) (s * p + t) := by
  intro v v'
  have hX : 1 ≤ 1 + ‖v‖ + ‖v'‖ := by linarith [norm_nonneg v, norm_nonneg v']
  set X := 1 + ‖v‖ + ‖v'‖ with hXd
  have hXs : 1 ≤ X ^ s := one_le_pow₀ hX
  have e1 : 1 + ‖S v‖ + ‖S v'‖ ≤ (1 + 2 * A) * X ^ s := by
    have a1 : ‖S v‖ ≤ A * X ^ s := (h1 v).trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith [norm_nonneg v']) s) hA)
    have a2 : ‖S v'‖ ≤ A * X ^ s := (h1 v').trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (by linarith [norm_nonneg v]) s) hA)
    nlinarith
  calc |F (S v) - F (S v')| ≤ L * (1 + ‖S v‖ + ‖S v'‖) ^ p * ‖S v - S v'‖ := hF _ _
    _ ≤ |L| * ((1 + 2 * A) * X ^ s) ^ p * (B * X ^ t * ‖v - v'‖) := by
        gcongr
        · exact le_abs_self L
        · exact h2 v v'
    _ = |L| * (1 + 2 * A) ^ p * B * X ^ (s * p + t) * ‖v - v'‖ := by
        rw [mul_pow, ← pow_mul, pow_add]
        ring

/-- Reindexing the coordinates keeps pseudo-Lipschitz. -/
lemma pseudoLipschitz_reindex {u N : ℕ} (f : Fin u → Fin N) {g : (Fin u → ℝ) → ℝ} {L : ℝ} {p : ℕ}
    (hg : PseudoLipschitz g L p) : PseudoLipschitz (fun w : Fin N → ℝ => g fun b => w (f b)) |L| p := by
  have hn : ∀ w : Fin N → ℝ, ‖fun b => w (f b)‖ ≤ ‖w‖ := fun w =>
    (pi_norm_le_iff_of_nonneg (norm_nonneg w)).2 fun b => norm_le_pi_norm w (f b)
  intro w w'
  calc |g (fun b => w (f b)) - g (fun b => w' (f b))|
      ≤ L * (1 + ‖fun b => w (f b)‖ + ‖fun b => w' (f b)‖) ^ p * ‖(fun b => w (f b)) - fun b => w' (f b)‖ :=
        hg _ _
    _ ≤ |L| * (1 + ‖w‖ + ‖w'‖) ^ p * ‖w - w'‖ := by
        have := hn (w - w')
        gcongr
        · exact le_abs_self L
        · exact hn w
        · exact hn w'
        · exact this

/-- Multiplying one coordinate by a pseudo-Lipschitz function of the row keeps pseudo-Lipschitz. -/
lemma pseudoLipschitz_update {N : ℕ} (j0 : Fin N) {c' F : (Fin N → ℝ) → ℝ} {L2 L : ℝ} {p2 p : ℕ}
    (hc : PseudoLipschitz c' L2 p2) (hF : PseudoLipschitz F L p) :
    ∃ L' p', PseudoLipschitz (fun v => F (Function.update v j0 (c' v * v j0))) L' p' := by
  set C2 := |c' 0| + |L2| with hC2
  have hC2n : 0 ≤ C2 := by positivity
  refine ⟨_, _, pseudoLipschitz_comp hF (fun v => Function.update v j0 (c' v * v j0))
    (A := 1 + C2) (B := 1 + |L2| + C2) (s := p2 + 2) (t := p2 + 1) (by positivity) ?_ ?_⟩
  · intro v
    have hY : 1 ≤ 1 + ‖v‖ := by linarith [norm_nonneg v]
    have hg := hc.growth v
    have hp : (1 + ‖v‖) ^ (p2 + 1) * (1 + ‖v‖) = (1 + ‖v‖) ^ (p2 + 2) := by ring
    have hp1 : 1 + ‖v‖ ≤ (1 + ‖v‖) ^ (p2 + 2) := by
      simpa using pow_le_pow_right₀ hY (show 1 ≤ p2 + 2 by omega)
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
    simp only [Function.update_apply]
    split_ifs
    · rw [Real.norm_eq_abs, abs_mul]
      calc |c' v| * |v j0| ≤ (C2 * (1 + ‖v‖) ^ (p2 + 1)) * (1 + ‖v‖) :=
            mul_le_mul hg (by simpa using (norm_le_pi_norm v j0).trans (by linarith)) (abs_nonneg _)
              (by positivity)
        _ ≤ (1 + C2) * (1 + ‖v‖) ^ (p2 + 2) := by
            rw [mul_assoc, hp]
            nlinarith [pow_nonneg (by linarith : (0 : ℝ) ≤ 1 + ‖v‖) (p2 + 2)]
    · calc ‖v j‖ ≤ ‖v‖ := norm_le_pi_norm v j
        _ ≤ (1 + C2) * (1 + ‖v‖) ^ (p2 + 2) := by
            nlinarith [pow_nonneg (by linarith : (0 : ℝ) ≤ 1 + ‖v‖) (p2 + 2)]
  · intro v v'
    have hX : 1 ≤ 1 + ‖v‖ + ‖v'‖ := by linarith [norm_nonneg v, norm_nonneg v']
    have hcd := hc.abs_const v v'
    have hg' := hc.growth v'
    have hD0 := norm_nonneg (v - v')
    have hvd : ∀ j, |v j - v' j| ≤ ‖v - v'‖ := fun j => by simpa using norm_le_pi_norm (v - v') j
    have hv0 : |v j0| ≤ 1 + ‖v‖ + ‖v'‖ := by
      simpa using (norm_le_pi_norm v j0).trans (by linarith [norm_nonneg v'] : ‖v‖ ≤ 1 + ‖v‖ + ‖v'‖)
    set X := 1 + ‖v‖ + ‖v'‖ with hXd
    set D := ‖v - v'‖ with hD
    have hXp : 1 ≤ X ^ (p2 + 1) := one_le_pow₀ hX
    have hg'' : |c' v'| ≤ C2 * X ^ (p2 + 1) := hg'.trans (mul_le_mul_of_nonneg_left
      (pow_le_pow_left₀ (by positivity) (by linarith [norm_nonneg v]) _) hC2n)
    have h0 : 0 ≤ X ^ p2 * X * D := by positivity
    refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
    simp only [Pi.sub_apply, Function.update_apply]
    split_ifs
    · rw [Real.norm_eq_abs]
      calc |c' v * v j0 - c' v' * v' j0| = |(c' v - c' v') * v j0 + c' v' * (v j0 - v' j0)| := by ring_nf
        _ ≤ |c' v - c' v'| * |v j0| + |c' v'| * |v j0 - v' j0| :=
            (abs_add_le _ _).trans (by rw [abs_mul, abs_mul])
        _ ≤ (|L2| * X ^ p2 * D) * X + (C2 * X ^ (p2 + 1)) * D :=
            add_le_add (mul_le_mul hcd hv0 (abs_nonneg _) (by positivity))
              (mul_le_mul hg'' (hvd j0) (abs_nonneg _) (by positivity))
        _ ≤ (1 + |L2| + C2) * X ^ (p2 + 1) * D := by
            rw [pow_succ]
            nlinarith [h0]
    · calc ‖v j - v' j‖ ≤ D := by simpa using hvd j
        _ ≤ (1 + |L2| + C2) * X ^ (p2 + 1) * D := by
            nlinarith [mul_le_mul_of_nonneg_right hXp hD0, abs_nonneg L2, mul_nonneg (abs_nonneg L2) hD0,
              mul_nonneg hC2n hD0, mul_nonneg (mul_nonneg (abs_nonneg L2) (pow_nonneg (by linarith : 0 ≤ X) (p2 + 1))) hD0,
              mul_nonneg (mul_nonneg hC2n (pow_nonneg (by linarith : 0 ≤ X) (p2 + 1))) hD0]

variable {u c ω φ ψ}

/-- **Pseudo-Lipschitz regularity survives the rewrite (R2), for ψ.** -/
theorem jointPL_rewritePsi {L : ℝ} {p : ℕ} (hc : PseudoLipschitz c L p) (hψ : JointPL ψ) :
    JointPL (rewritePsi u c ψ) := by
  intro a
  obtain ⟨L1, p1, hF⟩ := hψ a
  by_cases h : a ≤ u
  · exact ⟨L1, p1, by simpa only [rewritePsi, scaleAt_of_le u c h] using hF⟩
  have hu : u < a := not_le.1 h
  have hb : ∀ b : Fin u, (b : ℕ) < a := fun b => by omega
  obtain ⟨L', p', h'⟩ := pseudoLipschitz_update (Fin.natAdd a ⟨u, hu⟩)
    (pseudoLipschitz_reindex (fun b : Fin u => Fin.castAdd a ⟨b, hb b⟩) hc) hF
  refine ⟨L', p', ?_⟩
  convert h' using 2 with v
  unfold rewritePsi
  refine congrArg₂ _ ?_ ?_
  · funext b
    rw [Function.update_of_ne]
    intro hne
    have := congrArg Fin.val hne
    simp at this
    have := b.isLt
    omega
  · funext d
    by_cases hd : (d : ℕ) = u
    · obtain rfl : d = ⟨u, hu⟩ := Fin.ext hd
      simp [scaleAt]
    · have hne : Fin.natAdd a d ≠ Fin.natAdd a ⟨u, hu⟩ := fun h => hd (by simpa using congrArg Fin.val h)
      rw [Function.update_of_ne hne]
      simp only [scaleAt, hd, ↓reduceDIte]

/-- **Pseudo-Lipschitz regularity survives the rewrite (R2), for φ.** ω is read only at index u. -/
theorem jointPL_rewritePhi {L : ℝ} {p : ℕ} (hc : PseudoLipschitz c L p) (hφ : JointPL φ)
    (hω : ∃ (L' : ℝ) (p' : ℕ), PseudoLipschitz (fun v : Fin (u + u) → ℝ =>
      ω u (fun b => v (Fin.castAdd u b)) (fun d => v (Fin.natAdd u d))) L' p') :
    JointPL (rewritePhi u c ω φ) := by
  intro a
  by_cases ha : a = u
  · subst ha
    simpa only [rewritePhi, ↓reduceIte] using hω
  · simpa only [rewritePhi, ha, ↓reduceIte] using jointPL_rewritePsi hc hφ a

end R2

/-- **Bounded moments transfer from P′ to P (R3).** Row norms of P are at most (1 + |c(m_(<u))|) times those of
    P′, and c of the (tight) moments is polynomially bounded. -/
theorem momBdd_of_rewrite (mat : ℕ → Fin M) (tr : ℕ → Bool) {σ : ℕ → ℝ} {L : ℝ} {p : ℕ}
    (hu : ∀ m v, σ u * φ u m v = c m * ω u m v) (hc : PseudoLipschitz c L p)
    (hψ' : JointPL (rewritePsi u c ψ)) {K : ℕ}
    (h : MomBdd (fun n Ws => GenX.gvarsT mat tr
      (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws)) :
    MomBdd (fun n Ws => GenX.gvarsT mat tr (xM σ φ ψ) n K Ws) := by
  intro q
  set G' : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin K → ℝ := fun n Ws => GenX.gvarsT mat tr
    (xM (Function.update σ u 1) (rewritePhi u c ω φ) (rewritePsi u c ψ)) n K Ws with hG'
  set mm : (n : ℕ) → (Idx M n → ℝ) → Fin u → ℝ := fun n Ws b => momF (rewritePsi u c ψ) (G' n Ws) b with hmm
  have hm : ∀ b : ℕ, Stab.BddInProb fun n Ws => |momF (rewritePsi u c ψ) (G' n Ws) b| := fun b => by
    by_cases hb : b ≤ K
    · exact tight_momF hψ' h b hb
    · refine (tight_const 0).mono (Eventually.of_forall fun n Ws => le_of_eq ?_)
      simp [GenX.momF_eq, hb]
  have hE : Stab.BddInProb fun n Ws => 1 + ‖mm n Ws‖ :=
    ((tight_const (1 : ℝ)).add (Tight.sum (univ : Finset (Fin u))
      (Y := fun (b : Fin u) n Ws => |momF (rewritePsi u c ψ) (G' n Ws) b|) fun b _ => hm b)).mono (Eventually.of_forall fun n Ws => by
      have := Stab.norm_pow_le_sum (mm n Ws) (m := 1) one_ne_zero
      simp only [pow_one] at this
      linarith)
  set C : ℝ := |c 0| + |L| with hC
  have hC0 : 0 ≤ C := by positivity
  set N : ℕ := (p + 1) * q with hN
  have hT : Stab.BddInProb fun n Ws => (1 + C) ^ q * (1 + ‖mm n Ws‖) ^ N :=
    (hE.pow (fun n Ws => by positivity) N).const_mul (by positivity)
  refine ((hT.mul (h q) fun n Ws => by positivity).mono (Eventually.of_forall fun n Ws => ?_))
  have hE1 : 1 ≤ 1 + ‖mm n Ws‖ := by linarith [norm_nonneg (mm n Ws)]
  have hcb : 1 + |c (mm n Ws)| ≤ (1 + C) * (1 + ‖mm n Ws‖) ^ (p + 1) := by
    have := hc.growth (mm n Ws)
    nlinarith [one_le_pow₀ (n := p + 1) hE1]
  have hrow : ∀ i, ‖GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i‖ ≤ (1 + |c (mm n Ws)|) * ‖G' n Ws i‖ := fun i => by
    rw [(gvarsT_scaled u c mat tr hu Ws K i)]
    exact norm_scaleAt_le u c (fun b => momF (rewritePsi u c ψ) (G' n Ws) b) _
  calc (∑ i, ‖GenX.gvarsT mat tr (xM σ φ ψ) n K Ws i‖ ^ q) / n
      ≤ (∑ i, ((1 + |c (mm n Ws)|) * ‖G' n Ws i‖) ^ q) / n :=
        div_le_div_of_nonneg_right (sum_le_sum fun i _ => pow_le_pow_left₀ (norm_nonneg _) (hrow i) q)
          (Nat.cast_nonneg n)
    _ = (1 + |c (mm n Ws)|) ^ q * ((∑ i, ‖G' n Ws i‖ ^ q) / n) := by
        simp only [mul_pow, ← mul_sum, mul_div_assoc]
    _ ≤ (1 + C) ^ q * (1 + ‖mm n Ws‖) ^ N * ((∑ i, ‖G' n Ws i‖ ^ q) / n) := by
        gcongr
        calc (1 + |c (mm n Ws)|) ^ q ≤ ((1 + C) * (1 + ‖mm n Ws‖) ^ (p + 1)) ^ q :=
              pow_le_pow_left₀ (by positivity) hcb q
          _ = (1 + C) ^ q * (1 + ‖mm n Ws‖) ^ N := by rw [mul_pow, ← pow_mul]

end TensorEngine.Programs.NoRank
