/- NE⊗OR⊤ programs: the limit object (P73 §5, the integrated-frozen program).

   Frozen register b is the outer nonlinearity integrated against the limit law of the earlier lines:
     H_b(u) = ∫ ψ_b(rowF u; rowF(Z ξ₁), …, rowF(Z ξ_(r_b))) dξ,   rowF u = (u, H_c(u^(<c)))_(c<b),
   ξ_l iid N(0, I_b) integrated one at a time (`vlim`), Z the limit G-var row map of the moment-free NETSOR⊤ program
   with inputs σ_a H_a (`zRow`). The definition recurses on b (H_b reads H_c, c < b, in its rows and in Z). The frozen
   program is that moment-free program; its limit row (Z, H(Z)) is the ket of the NE⊗OR⊤ program. Main fact here:
   every frozen register is pseudo-Lipschitz (`frz_pl`), so the frozen program is a jointly pseudo-Lipschitz NETSOR⊤
   program. -/
import TensorEngine.Proofs.Programs.General.X.Congr
import TensorEngine.Proofs.Programs.Outer.Kernel
import TensorEngine.Proofs.Programs.Outer.Lang

open MeasureTheory ProbabilityTheory Filter

noncomputable section

namespace TensorEngine.Programs.Outer

open Limits (PLn PseudoLipschitz)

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
  vlim (fun x => rowF (fun a v => if _h : a < b then frz K a v else 0) b
      (zRow mat tr σ K b (fun a v => if _h : a < b then frz K a v else 0) x)) (r b)
    (fun w => ψ b (rowF (fun a v => if _h : a < b then frz K a v else 0) b u) w)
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
    frz mat tr σ r ψ K b u = vlim (fun x => rowF (frz mat tr σ r ψ K) b (zRow mat tr σ K b (frz mat tr σ r ψ K) x))
      (r b) (fun w => ψ b (rowF (frz mat tr σ r ψ K) b u) w) := by
  have h : ∀ a < b, (fun v => if _h : a < b then frz mat tr σ r ψ K a v else 0) = frz mat tr σ r ψ K a :=
    fun a ha => funext fun v => dif_pos ha
  rw [frz, rowF_congr h, zRow_congr K h]

lemma vlim_one {j k : ℕ} (Φ : (Fin j → ℝ) → Fin k → ℝ) : ∀ r, vlim Φ r (fun _ => 1) = 1
  | 0 => rfl
  | r + 1 => by simp [vlim, vlim_one Φ r]

lemma vlim_of_order_zero {j k r : ℕ} (Φ : (Fin j → ℝ) → Fin k → ℝ) (hr : r = 0)
    (q : (Fin r → Fin k → ℝ) → ℝ) :
    vlim Φ r q = q (fun i => absurd i.isLt (by omega)) := by
  subst hr
  exact congrArg q (funext fun i => i.elim0)

/-! ### Regularity -/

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

/-- **Every frozen register is pseudo-Lipschitz** (P73 §2.1 (2) along the recursion). -/
theorem frz_pl (hψ : KernPL r ψ) (K : ℕ) : ∀ b, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (frz mat tr σ r ψ K b) L p := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  have hR := coordPL_rowF (H := frz mat tr σ r ψ K) ih
  have hRZ := CoordPL.comp hR (coordPL_zRow (mat := mat) (tr := tr) (σ := σ) (H := frz mat tr σ r ψ K) K ih)
  obtain ⟨L, p, hpl⟩ := hψ b
  obtain ⟨L', hF⟩ := vlim_pl hRZ (r b) hpl
  have e : frz mat tr σ r ψ K b = fun u => (fun x => vlim (fun x => rowF (frz mat tr σ r ψ K) b
      (zRow mat tr σ K b (frz mat tr σ r ψ K) x)) (r b) (fun w => ψ b x w)) (rowF (frz mat tr σ r ψ K) b u) :=
    funext fun u => frz_eq r ψ K b u
  rw [e]
  exact StableDeg.pl_comp_Z hR hF

/-- **A positive bounded kernel has a positive bounded frozen register**: 0 < ψ_b ≤ B gives 0 < H_b ≤ B. -/
theorem frz_pos (hψ : KernPL r ψ) (K : ℕ) {b : ℕ} {B : ℝ} (hb : ∀ x w, 0 < ψ b x w ∧ ψ b x w ≤ B)
    (u : Fin b → ℝ) : 0 < frz mat tr σ r ψ K b u ∧ frz mat tr σ r ψ K b u ≤ B := by
  have hH : ∀ a < b, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (frz mat tr σ r ψ K a) L p := fun a _ => frz_pl r ψ hψ K a
  have hRZ := CoordPL.comp (coordPL_rowF hH) (coordPL_zRow (mat := mat) (tr := tr) (σ := σ) K hH)
  obtain ⟨L, p, hpl⟩ := hψ b
  rw [frz_eq]
  exact vlim_pos hRZ (r b) hpl (fun x => hb x.1 x.2) _

end TensorEngine.Programs.Outer
