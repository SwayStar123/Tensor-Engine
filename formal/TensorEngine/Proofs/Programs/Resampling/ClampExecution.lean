/- Executed programs agree until a moment leaves the clipping box. -/
import TensorEngine.Proofs.Programs.Degenerate.Cvp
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

/-- Executed rows and all their readout moments agree before escape. -/
lemma exec_rows_clampAt (center : ℕ → ℝ) {δ : ℝ} (hδ : 0 < δ) {u n : ℕ}
    {W : Idx M n → ℝ} (hgood : ∀ b < u, |(p.clampedAt center δ).moment u b n W - center b| < δ) :
    (p.clampedAt center δ).rows u n W = p.rows u n W ∧
    ∀ b ≤ u, (p.clampedAt center δ).moment u b n W = p.moment u b n W := by
  have h := RatesGen.exec_agree_at p.mat p.tr p.σ (K := u)
    (φ := (p.clampedAt center δ).φ) (ψ := (p.clampedAt center δ).ψ) (φ' := p.φ) (ψ' := p.ψ) W
  have hr := h fun k hk x => by
    have hnorm : ‖(fun b : Fin k => (p.clampedAt center δ).moment u b n W) - (fun b : Fin k => center b)‖ ≤ δ :=
      (pi_norm_le_iff_of_nonneg hδ.le).2 fun b => by
        rw [Real.norm_eq_abs]
        exact (hgood b (b.isLt.trans_le hk)).le
    exact ⟨congrArg (fun m => p.φ k m x) (clampBox_eq hnorm),
      congrArg (fun m => p.ψ k m x) (clampBox_eq hnorm)⟩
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
  have hnorm : ‖m - (fun b : Fin a => center b)‖ ≤ δ :=
    (pi_norm_le_iff_of_nonneg hδ.le).2 fun b => by
      rw [Real.norm_eq_abs]
      exact (hgood b (b.isLt.trans_le ha)).le
  change p.σ a * p.φ a (clampBox (fun b => center b) δ m)
    (fun j => (p.clampedAt center δ).rows u n W i (Fin.castLE ha j)) =
      p.σ a * p.φ a (fun b => p.moment u b n W) (fun j => p.rows u n W i (Fin.castLE ha j))
  rw [clampBox_eq hnorm, hr]
  exact congrArg (fun x => p.σ a * p.φ a x _) (funext fun b => hm b (b.isLt.le.trans ha))

/-- Pivots through the agreed prefix, for a clamp around an arbitrary center. -/
lemma exec_pivot_clampAt (center : ℕ → ℝ) {δ : ℝ} (hδ : 0 < δ) {u n a : ℕ}
    {W : Idx M n → ℝ} (ha : a ≤ u)
    (hgood : ∀ b < u, |(p.clampedAt center δ).moment u b n W - center b| < δ)
    (hr : (p.clampedAt center δ).rows u n W = p.rows u n W)
    (hm : ∀ b ≤ u, (p.clampedAt center δ).moment u b n W = p.moment u b n W) :
    (p.clampedAt center δ).pivot n a W = p.pivot n a W := by
  let q := p.clampedAt center δ
  change empPivot p.mat p.tr p.σ q.φ q.ψ n a W = empPivot p.mat p.tr p.σ p.φ p.ψ n a W
  rw [← empPivot_stage p.mat p.tr p.σ q.φ q.ψ ha W, ← empPivot_stage p.mat p.tr p.σ p.φ p.ψ ha W]
  exact cholRec_congr _ a (fun b c hb hc => congrArg₂ ip
    (exec_xin_clampAt p center hδ hgood hr hm (hb.trans ha))
    (exec_xin_clampAt p center hδ hgood hr hm (hc.trans ha))) a

private lemma good_of_not_escape {δ : ℝ} {u n : ℕ} {W : Idx M n → ℝ}
    (hW : W ∉ escape p (p.clamped δ) u u δ n) :
    ∀ b < u, |(p.clamped δ).moment u b n W - p.mstar b| < δ :=
  fun b hb => lt_of_not_ge fun hx => hW ⟨b, hb, hx⟩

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

lemma exec_pivot_clamp {δ : ℝ} (hδ : 0 < δ) {u n : ℕ} (hu : u ≤ p.K)
    {W : Idx M n → ℝ} (hW : W ∉ escape p (p.clamped δ) u u δ n)
    (hr : (p.clamped δ).rows u n W = p.rows u n W)
    (hm : ∀ b ≤ u, (p.clamped δ).moment u b n W = p.moment u b n W) :
    (p.clamped δ).pivot n u W = p.pivot n u W :=
  exec_pivot_clampAt p p.mstar hδ le_rfl (good_of_not_escape p hW) hr hm

lemma exec_eq_clamp_of_not_bad {δ : ℝ} (hδ : 0 < δ) {u n : ℕ} (hu : u ≤ p.K)
    {W : Idx M n → ℝ} (hW : W ∉ escape p (p.clamped δ) u u δ n) :
    (p.clamped δ).rows u n W = p.rows u n W ∧
    (∀ b ≤ u, (p.clamped δ).moment u b n W = p.moment u b n W) ∧
    (p.clamped δ).pivot n u W = p.pivot n u W := by
  let h := exec_rows_clamp p hδ hW
  exact ⟨h.1, h.2, exec_pivot_clamp p hδ hu hW h.1 h.2⟩

end TensorEngine.Programs.GenX.ParamControlled
