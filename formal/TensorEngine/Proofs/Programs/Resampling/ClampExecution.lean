/- Executed programs agree until a moment leaves the clipping box. -/
import TensorEngine.Proofs.Programs.Resampling.Spec
import TensorEngine.Proofs.RatesGeneral.MasterClamp

open MeasureTheory
noncomputable section
namespace TensorEngine.Programs.GenX.ParamControlled

variable {M : ℕ} (p : Spec M)

/-- Coordinatewise projection onto a closed sup-norm box. -/
def clampBox {a : ℕ} (m₀ : Fin a → ℝ) (δ : ℝ) (m : Fin a → ℝ) : Fin a → ℝ :=
  m₀ + RatesGen.clampM (δ - 1) (m - m₀)

/-- Clamp each moment argument around its limiting value. -/
def Spec.clampedAt (center : ℕ → ℝ) (δ : ℝ) : Spec M :=
  { p with
    φ := fun a m u => p.φ a (clampBox (fun b => center b) δ m) u
    ψ := fun a m u => p.ψ a (clampBox (fun b => center b) δ m) u }

/-- Clamp around the program's starred moments. -/
abbrev Spec.clamped (δ : ℝ) : Spec M := p.clampedAt p.mstar δ

/-- Escape of any moment strictly before u. -/
def escape (q : Spec M) (k u : ℕ) (δ : ℝ) (n : ℕ) : Set (Idx M n → ℝ) :=
  {W | ∃ b < u, δ ≤ |q.moment k b n W - p.mstar b|}

lemma clampBox_eq {a : ℕ} {m₀ m : Fin a → ℝ} {δ : ℝ} (hm : ‖m - m₀‖ ≤ δ) :
    clampBox m₀ δ m = m := by
  unfold clampBox
  have h : ‖m - m₀‖ ≤ (δ - 1) + 1 := by linarith
  rw [RatesGen.clampM_eq h]
  abel

lemma continuous_clampBox {a : ℕ} (m₀ : Fin a → ℝ) (δ : ℝ) :
    Continuous (clampBox m₀ δ) :=
  continuous_const.add ((RatesGen.continuous_clampM _ a).comp (continuous_id.sub continuous_const))

lemma clampBox_dist_le {a : ℕ} (m₀ m : Fin a → ℝ) {δ : ℝ} (hδ : 0 ≤ δ) :
    ‖clampBox m₀ δ m - m₀‖ ≤ δ := by
  have e : (δ-1)+1 = δ := by ring
  unfold clampBox
  rw [add_comm m₀, add_sub_cancel_right]
  refine (pi_norm_le_iff_of_nonneg hδ).2 fun j => ?_
  rw [Real.norm_eq_abs, abs_le]
  simp only [RatesGen.clampM, e]
  exact ⟨le_max_left _ _, max_le (by linarith) (min_le_left _ _)⟩

/-- A finite collection of monotone local conditions has a common positive radius. -/
lemma commonFiniteRadius {P : ℕ → ℝ → Prop} {K : ℕ}
    (hp : ∀ a ≤ K, ∃ δ > 0, P a δ)
    (hmono : ∀ a {r s : ℝ}, r ≤ s → P a s → P a r) :
    ∃ r > 0, ∀ a ≤ K, P a r := by
  induction K with
  | zero =>
    obtain ⟨r, hr, h⟩ := hp 0 le_rfl
    exact ⟨r, hr, fun a ha => (Nat.eq_zero_of_le_zero ha).symm ▸ h⟩
  | succ k ih =>
    obtain ⟨r, hr, h⟩ := ih (fun a ha => hp a (ha.trans (Nat.le_succ k)))
    obtain ⟨s, hs, hlast⟩ := hp (k+1) le_rfl
    refine ⟨min r s, lt_min hr hs, fun a ha => ?_⟩
    rcases ha.lt_or_eq with hlt | rfl
    · exact hmono a (min_le_left _ _) (h a (Nat.le_of_lt_succ hlt))
    · exact hmono _ (min_le_right _ _) hlast

/-- A prefix inside the moment box is unchanged by clamping. -/
private lemma clampBox_prefix {δ : ℝ} (hδ : 0 < δ) {m center : ℕ → ℝ} {a u : ℕ}
    (hgood : ∀ b < u, |m b - center b| < δ) (ha : a ≤ u) :
    clampBox (fun b : Fin a => center b) δ (fun b : Fin a => m b) = fun b : Fin a => m b := by
  apply clampBox_eq
  exact (pi_norm_le_iff_of_nonneg hδ.le).2 fun b => by
    rw [Real.norm_eq_abs]
    exact (hgood b (b.isLt.trans_le ha)).le

/-- Executed rows and all their readout moments agree before escape. -/
lemma exec_rows_clampAt (center : ℕ → ℝ) {δ : ℝ} (hδ : 0 < δ) {u n : ℕ}
    {W : Idx M n → ℝ} (hgood : ∀ b < u, |(p.clampedAt center δ).moment u b n W - center b| < δ) :
    (p.clampedAt center δ).rows u n W = p.rows u n W ∧
    ∀ b ≤ u, (p.clampedAt center δ).moment u b n W = p.moment u b n W := by
  have h := RatesGen.exec_agree_at p.mat p.tr p.σ (K := u)
    (φ := (p.clampedAt center δ).φ) (ψ := (p.clampedAt center δ).ψ) (φ' := p.φ) (ψ' := p.ψ) W
  have hr := h fun k hk x => by
    have hfix := clampBox_prefix hδ hgood hk
    exact ⟨congrArg (fun m => p.φ k m x) hfix, congrArg (fun m => p.ψ k m x) hfix⟩
  exact ⟨hr.1.symm, fun b hb => (hr.2 b hb).symm⟩

lemma exec_xin_clampAt (center : ℕ → ℝ) {δ : ℝ} (hδ : 0 < δ) {u n : ℕ}
    {W : Idx M n → ℝ} (hgood : ∀ b < u, |(p.clampedAt center δ).moment u b n W - center b| < δ)
    (hr : (p.clampedAt center δ).rows u n W = p.rows u n W)
    (hm : ∀ b ≤ u, (p.clampedAt center δ).moment u b n W = p.moment u b n W) {a : ℕ} (ha : a ≤ u) :
    xin (xM p.σ (p.clampedAt center δ).φ (p.clampedAt center δ).ψ) ((p.clampedAt center δ).rows u n W) a =
      xin (xM p.σ p.φ p.ψ) (p.rows u n W) a := by
  funext i
  rw [xin_xM _ _ _ _ ha, xin_xM _ _ _ _ ha]
  let m (b : Fin a) := (p.clampedAt center δ).moment u b n W
  change p.σ a * p.φ a (clampBox (fun b => center b) δ m)
    (fun j => (p.clampedAt center δ).rows u n W i (Fin.castLE ha j)) =
      p.σ a * p.φ a (fun b => p.moment u b n W) (fun j => p.rows u n W i (Fin.castLE ha j))
  rw [clampBox_prefix hδ hgood ha, hr]
  exact congrArg (fun x => p.σ a * p.φ a x _) (funext fun b => hm b (b.isLt.le.trans ha))

private lemma good_of_not_escape {q : Spec M} {δ : ℝ} {u n : ℕ} {W : Idx M n → ℝ}
    (hW : W ∉ escape p q u u δ n) :
    ∀ b < u, |q.moment u b n W - p.mstar b| < δ :=
  fun b hb => lt_of_not_ge fun hx => hW ⟨b, hb, hx⟩

/-- The clamped execution cannot leave the box before the original execution. -/
lemma escape_clamped_subset {δ : ℝ} (hδ : 0 < δ) (u n : ℕ) :
    escape p (p.clamped δ) u u δ n ⊆ escape p p u u δ n := by
  rintro W ⟨b, hb, hbad⟩
  by_contra hW
  have he := RatesGen.exec_agree_at p.mat p.tr p.σ (K := u) (φ := p.φ) (ψ := p.ψ)
    (φ' := (p.clamped δ).φ) (ψ' := (p.clamped δ).ψ) W
  have hm := he fun k hk x => by
    have hfix := (clampBox_prefix hδ (good_of_not_escape p hW) hk).symm
    exact ⟨congrArg (fun m => p.φ k m x) hfix, congrArg (fun m => p.ψ k m x) hfix⟩
  have heq : (p.clamped δ).moment u b n W = p.moment u b n W := hm.2 b hb.le
  exact hW ⟨b, hb, heq ▸ hbad⟩

lemma exec_rows_clamp {δ : ℝ} (hδ : 0 < δ) {u n : ℕ}
    {W : Idx M n → ℝ} (hW : W ∉ escape p (p.clamped δ) u u δ n) :
    (p.clamped δ).rows u n W = p.rows u n W ∧
    ∀ b ≤ u, (p.clamped δ).moment u b n W = p.moment u b n W :=
  exec_rows_clampAt p p.mstar hδ (good_of_not_escape p hW)

lemma exec_xin_clamp {δ : ℝ} (hδ : 0 < δ) {u n : ℕ}
    {W : Idx M n → ℝ} (hW : W ∉ escape p (p.clamped δ) u u δ n)
    (hr : (p.clamped δ).rows u n W = p.rows u n W)
    (hm : ∀ b ≤ u, (p.clamped δ).moment u b n W = p.moment u b n W) {a : ℕ} (ha : a ≤ u) :
    xin (xM p.σ (p.clamped δ).φ (p.clamped δ).ψ) ((p.clamped δ).rows u n W) a =
      xin (xM p.σ p.φ p.ψ) (p.rows u n W) a :=
  exec_xin_clampAt p p.mstar hδ (good_of_not_escape p hW) hr hm ha

end TensorEngine.Programs.GenX.ParamControlled
