/- NE⊗OR⊤ programs: the limit object (P73 §5, the integrated-frozen program).

   Frozen register b is the outer nonlinearity integrated against the limit law of the earlier lines:
     H_b(u) = ∫ ψ_b(rowF u; rowF(Z ξ₁), …, rowF(Z ξ_(r_b))) dξ,   rowF u = (u, H_c(u^(<c)))_(c<b),
   ξ_l iid N(0, I_b), Z the limit G-var row map of the moment-free NETSOR⊤ program with inputs σ_a H_a (`zRow`).
   The definition recurses on b (H_b reads H_c, c < b, in its rows and in Z). The frozen program is that moment-free
   program; its limit row (Z, H(Z)) is the ket of the NE⊗OR⊤ program. Main fact here: every frozen register is
   pseudo-Lipschitz (`frz_pl`), so the frozen program is a jointly pseudo-Lipschitz NETSOR⊤ program. -/
import TensorEngine.Proofs.Programs.General.X.Congr
import TensorEngine.Proofs.Programs.General.X.MRowLoc
import TensorEngine.Proofs.Programs.Outer.Kernel
import TensorEngine.Proofs.Programs.Outer.Lang
import TensorEngine.Proofs.StableDegree.Upgrade

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PseudoLipschitz)

/-- Every kernel is pseudo-Lipschitz jointly in (outer row, summed rows). -/
def KernPL (r : ℕ → ℕ) (ψ : Kern r) : Prop :=
  ∀ b, ∃ (L : ℝ) (p : ℕ), PLn (fun q : (Fin (b + b) → ℝ) × (Fin (r b) → Fin (b + b) → ℝ) => ψ b q.1 q.2) L p

/-- Frozen programs read no moments. -/
def psi0 : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun _ _ _ => 0

/-- The moment-free NETSOR⊤⁺ input map of frozen registers H. -/
def phiH (H : (a : ℕ) → (Fin a → ℝ) → ℝ) : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ := fun a _ v => H a v

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (r : ℕ → ℕ) (ψ : Kern r)

/-- The limit G-var row map of the first b lines with frozen registers H (horizon K). -/
def zRow (K b : ℕ) (H : (a : ℕ) → (Fin a → ℝ) → ℝ) : (Fin b → ℝ) → Fin b → ℝ :=
  GenX.zG mat tr σ (phiH H) b (GenX.thetaStarG mat tr σ (phiH H) psi0 K b)

/-- The frozen row (u, H_c(u^(<c)))_(c<b) of a G-var row u. -/
def rowF (H : (a : ℕ) → (Fin a → ℝ) → ℝ) (b : ℕ) (u : Fin b → ℝ) : Fin (b + b) → ℝ :=
  Fin.append u fun c : Fin b => H c fun d : Fin c => u (Fin.castLE c.isLt.le d)

/-- The frozen registers (horizon K). -/
def frz (K b : ℕ) (u : Fin b → ℝ) : ℝ :=
  ∫ ξ, ψ b (rowF (fun a v => if _h : a < b then frz K a v else 0) b u)
      (fun l => rowF (fun a v => if _h : a < b then frz K a v else 0) b
        (zRow mat tr σ K b (fun a v => if _h : a < b then frz K a v else 0) (ξ l))) ∂(gPi (r b) b)
termination_by b

variable {mat tr σ}

lemma rowF_congr {H H' : (a : ℕ) → (Fin a → ℝ) → ℝ} {b : ℕ} (h : ∀ a < b, H a = H' a) : rowF H b = rowF H' b := by
  funext u
  unfold rowF
  congr 1
  funext c
  rw [h c c.isLt]

lemma zRow_congr {H H' : (a : ℕ) → (Fin a → ℝ) → ℝ} (K : ℕ) {b : ℕ} (h : ∀ a < b, H a = H' a) :
    zRow mat tr σ K b H = zRow mat tr σ K b H' := by
  unfold zRow
  rw [← GenX.thetaStarG_congr_at (φ := phiH H) (φ' := phiH H') (ψ := psi0) (ψ' := psi0) mat tr σ K b
    fun a ha u => ⟨congrFun (h a ha) u, rfl⟩]
  exact GenX.zG_congr_phi mat tr σ _ fun a ha u => congrFun (h a ha) u

lemma frz_eq (K b : ℕ) (u : Fin b → ℝ) :
    frz mat tr σ r ψ K b u = ∫ ξ, ψ b (rowF (frz mat tr σ r ψ K) b u)
      (fun l => rowF (frz mat tr σ r ψ K) b (zRow mat tr σ K b (frz mat tr σ r ψ K) (ξ l))) ∂(gPi (r b) b) := by
  have h : ∀ a < b, (fun v => if _h : a < b then frz mat tr σ r ψ K a v else 0) = frz mat tr σ r ψ K a :=
    fun a ha => funext fun v => dif_pos ha
  rw [frz, rowF_congr h, zRow_congr K h]

/-! ### Regularity -/

/-- The coordinates of a vector map are pseudo-Lipschitz. -/
def CoordPL {j k : ℕ} (Φ : (Fin j → ℝ) → Fin k → ℝ) : Prop :=
  ∀ c, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun ξ => Φ ξ c) L p

lemma pl_coord {k : ℕ} (c : Fin k) : PseudoLipschitz (fun u : Fin k → ℝ => u c) 1 0 := fun u u' => by
  simpa using norm_le_pi_norm (u - u') c

/-- A row map with pseudo-Lipschitz coordinates is polynomially bounded. -/
lemma CoordPL.growth {j k : ℕ} {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : CoordPL Φ) :
    ∃ (C : ℝ) (q : ℕ), 0 ≤ C ∧ ∀ ξ, ‖Φ ξ‖ ≤ C * (1 + ‖ξ‖) ^ q := by
  choose L p hpl using hΦ
  refine ⟨∑ c, (|Φ 0 c| + |L c|), ∑ c, (p c + 1), by positivity, fun ξ => ?_⟩
  have h1 : 1 ≤ 1 + ‖ξ‖ := by linarith [norm_nonneg ξ]
  refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun c => ?_
  rw [Real.norm_eq_abs]
  refine ((hpl c).growth ξ).trans ?_
  gcongr
  · exact Finset.single_le_sum (f := fun c => |Φ 0 c| + |L c|) (fun _ _ => by positivity) (Finset.mem_univ c)
  · exact Finset.single_le_sum (f := fun c => p c + 1) (fun _ _ => Nat.zero_le _) (Finset.mem_univ c)

lemma CoordPL.comp {i j k : ℕ} {Φ : (Fin j → ℝ) → Fin k → ℝ} {Ψ : (Fin i → ℝ) → Fin j → ℝ} (hΦ : CoordPL Φ)
    (hΨ : CoordPL Ψ) : CoordPL (fun ξ => Φ (Ψ ξ)) := fun c => by
  obtain ⟨L, p, h⟩ := hΦ c
  exact StableDeg.pl_comp_Z hΨ h

/-- The frozen row is coordinatewise pseudo-Lipschitz when the registers it reads are. -/
lemma coordPL_rowF {H : (a : ℕ) → (Fin a → ℝ) → ℝ} {b : ℕ}
    (hH : ∀ a < b, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (H a) L p) :
    CoordPL (rowF H b) := fun c => by
  refine Fin.addCases (fun c => ⟨1, 0, ?_⟩) (fun c => ?_) c
  · simpa [rowF] using pl_coord c
  · obtain ⟨L, p, h⟩ := hH c c.isLt
    simp only [rowF, Fin.append_right]
    exact StableDeg.pl_comp_Z (Z := fun (u : Fin b → ℝ) (d : Fin c) => u (Fin.castLE c.isLt.le d))
      (fun d => ⟨1, 0, pl_coord _⟩) h

/-- Registers that are each pseudo-Lipschitz give a jointly pseudo-Lipschitz (moment-free) input map. -/
lemma jointPL_phiH {H : (a : ℕ) → (Fin a → ℝ) → ℝ} (hH : ∀ a, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (H a) L p) :
    GenX.JointPL (phiH H) := fun a => by
  obtain ⟨L, p, h⟩ := hH a
  exact StableDeg.pl_comp_Z (Z := fun (v : Fin (a + a) → ℝ) (d : Fin a) => v (Fin.natAdd a d))
    (fun d => ⟨1, 0, pl_coord _⟩) h

/-- Registers truncated to the lines below b. -/
def trunc (H : (a : ℕ) → (Fin a → ℝ) → ℝ) (b : ℕ) : (a : ℕ) → (Fin a → ℝ) → ℝ := fun a v => if a < b then H a v else 0

lemma trunc_eq {H : (a : ℕ) → (Fin a → ℝ) → ℝ} {a b : ℕ} (ha : a < b) : trunc H b a = H a :=
  funext fun _ => if_pos ha

lemma pl_trunc {H : (a : ℕ) → (Fin a → ℝ) → ℝ} {b : ℕ}
    (hH : ∀ a < b, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (H a) L p) (a : ℕ) :
    ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (trunc H b a) L p := by
  by_cases ha : a < b
  · rw [trunc_eq ha]
    exact hH a ha
  · exact ⟨0, 0, fun u u' => by simp [trunc, ha]⟩

/-- The limit G-var row map is coordinatewise pseudo-Lipschitz when every register below b is. -/
lemma coordPL_zRow {H : (a : ℕ) → (Fin a → ℝ) → ℝ} (K : ℕ) {b : ℕ}
    (hH : ∀ a < b, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (H a) L p) : CoordPL (zRow mat tr σ K b H) := fun c => by
  rw [zRow_congr K (H' := trunc H b) fun a ha => (trunc_eq ha).symm]
  exact (GenX.locPL_stGM mat tr σ _ (jointPL_phiH (pl_trunc hH)) b _ c 0).pl_at

lemma CoordPL.continuous {j k : ℕ} {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : CoordPL Φ) : Continuous Φ :=
  StableDeg.continuous_Z hΦ

/-- r iid copies of a row map with pseudo-Lipschitz coordinates have finite polynomial moments under `gPi`. -/
lemma integrable_rows {j k : ℕ} {Φ : (Fin j → ℝ) → Fin k → ℝ} (hΦ : CoordPL Φ) (r q : ℕ) :
    Integrable (fun ξ : Fin r → Fin j → ℝ => (1 + ‖fun l => Φ (ξ l)‖) ^ q) (gPi r j) := by
  obtain ⟨C, s, hC, hg⟩ := hΦ.growth
  refine ((integrable_one_add_norm_pow_gPi r j (s * q)).const_mul ((1 + C) ^ q)).mono'
    (Continuous.aestronglyMeasurable (by
      have := hΦ.continuous
      fun_prop)) (Eventually.of_forall fun ξ => ?_)
  have h1 : 1 ≤ (1 + ‖ξ‖) ^ s := one_le_pow₀ (by linarith [norm_nonneg ξ])
  have hW : ‖fun l => Φ (ξ l)‖ ≤ C * (1 + ‖ξ‖) ^ s := (pi_norm_le_iff_of_nonneg (by positivity)).2 fun l =>
    (hg (ξ l)).trans (by gcongr; exact norm_le_pi_norm ξ l)
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), pow_mul, ← mul_pow]
  refine pow_le_pow_left₀ (by positivity) ?_ q
  nlinarith

/-- **Every frozen register is pseudo-Lipschitz** (P73 §2.1 (2) along the recursion). -/
theorem frz_pl (hψ : KernPL r ψ) (K : ℕ) : ∀ b, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (frz mat tr σ r ψ K b) L p := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  have hR := coordPL_rowF (H := frz mat tr σ r ψ K) ih
  have hRZ := CoordPL.comp hR (coordPL_zRow (mat := mat) (tr := tr) (σ := σ) (H := frz mat tr σ r ψ K) K ih)
  obtain ⟨L, p, hpl⟩ := hψ b
  have hF := hpl.integral (W := fun ξ : Fin (r b) → Fin b → ℝ => fun l => rowF (frz mat tr σ r ψ K) b
      (zRow mat tr σ K b (frz mat tr σ r ψ K) (ξ l)))
    (continuous_pi fun l => hRZ.continuous.comp (continuous_apply l)).aestronglyMeasurable
    (integrable_rows hRZ (r b) (p + 1))
  have e : frz mat tr σ r ψ K b = fun u => (fun w => ∫ ξ, ψ b w (fun l => rowF (frz mat tr σ r ψ K) b
      (zRow mat tr σ K b (frz mat tr σ r ψ K) (ξ l))) ∂(gPi (r b) b)) (rowF (frz mat tr σ r ψ K) b u) :=
    funext fun u => frz_eq r ψ K b u
  rw [e]
  exact StableDeg.pl_comp_Z hR hF

end TensorEngine.Programs.Outer
