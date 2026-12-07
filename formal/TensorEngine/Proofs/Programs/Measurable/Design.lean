/- The designs of the measurable induction (P76 §5 at unequal widths, any transposes; gaps G5a, G9, S2).

   A design indexes the experiments z along a filter F: a width N_z, windows m_z ≤ r_z(o) ≤ N_z and per-class weights
   ω_z(c), with inputs x_a(i) = ω_z(c_a) 1{i < r_z(o_a)} x̃_a(u_i) (`Design.weighted`). A class's window o_c is
   its input side; the output window of instruction k is the window of its opposite class (`Design.oOut`). Along F,
   κ_a = ω_a² r_a / N → 1 (`Design.gram`); when k has an earlier opposite use (class U), ω_k ω_U r_k / N → θ_k
   (`Design.dscale`, the d-term factor of the limit law) and N ≤ K r_U (`Design.width`). Gates read only the
   coordinates of their input window (`Design.reads`), so a test reading one window (`Design.Adm`) is averaged against
   rows that follow μ. The induction proves window averages of admissible tests at rate m_z⁻ˢ for every s,
   eventually along F (`Design.Rate`); the square design (F = ⊤, unit weights, one window, θ ≡ 1) is P76's setting
   (`squareDesign`). -/
import TensorEngine.Proofs.Programs.Measurable.Limit
import TensorEngine.Proofs.Programs.Measurable.RowConcentration

open Finset MeasureTheory Filter
open scoped ENNReal Topology

noncomputable section

namespace TensorEngine.Programs.Measurable

open TensorEngine.Programs

section WinAvg

variable {n : ℕ}

lemma winAvg_self (g : Fin n → ℝ) : winAvg n g = (n : ℝ)⁻¹ * ∑ i, g i := by
  simp only [winAvg, Fin.is_lt, ite_true]

lemma winAvg_const {r : ℕ} (h0 : 0 < r) (hr : r ≤ n) (c : ℝ) : winAvg r (fun _ : Fin n => c) = c := by
  rw [winAvg_eq hr, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_assoc,
    inv_mul_cancel₀ (Nat.cast_ne_zero.2 h0.ne'), one_mul]

lemma winAvg_mono (r : ℕ) {g h : Fin n → ℝ} (hgh : ∀ i : Fin n, (i : ℕ) < r → g i ≤ h i) :
    winAvg r g ≤ winAvg r h :=
  mul_le_mul_of_nonneg_left (sum_le_sum fun i _ => by
    split_ifs with hi
    exacts [hgh i hi, le_rfl]) (by positivity)

lemma winAvg_nonneg (r : ℕ) {g : Fin n → ℝ} (hg : ∀ i, 0 ≤ g i) : 0 ≤ winAvg r g :=
  mul_nonneg (by positivity) (sum_nonneg fun i _ => by
    split_ifs
    exacts [hg i, le_rfl])



lemma winAvg_sub (r : ℕ) (g h : Fin n → ℝ) : winAvg r (fun i => g i - h i) = winAvg r g - winAvg r h := by
  simp only [winAvg, ← mul_sub, ← sum_sub_distrib]
  exact congrArg _ (sum_congr rfl fun i _ => by split_ifs <;> ring)

lemma winAvg_mul_const (r : ℕ) (g : Fin n → ℝ) (c : ℝ) : winAvg r (fun i => g i * c) = winAvg r g * c := by
  simp only [winAvg, mul_assoc, sum_mul]
  exact congrArg _ (sum_congr rfl fun i _ => by split_ifs <;> ring)

lemma abs_winAvg_le (r : ℕ) (g : Fin n → ℝ) : |winAvg r g| ≤ winAvg r fun i => |g i| := by
  simp only [winAvg, abs_mul, abs_inv, Nat.abs_cast]
  exact mul_le_mul_of_nonneg_left ((abs_sum_le_sum_abs _ _).trans_eq
    (sum_congr rfl fun i _ => by split_ifs <;> simp)) (by positivity)

/-- (1/N) Σ_i c 1{i < r} g_i = (c r / N) winAvg_r g. -/
lemma inv_mul_sum_window {r : ℕ} (hr : 0 < r) (c : ℝ) (g : Fin n → ℝ) :
    (n : ℝ)⁻¹ * ∑ i : Fin n, (if (i : ℕ) < r then c else 0) * g i = c * r / n * winAvg r g := by
  rw [winAvg, ← mul_assoc, mul_sum, mul_sum]
  refine sum_congr rfl fun i _ => ?_
  have : (r : ℝ) ≠ 0 := Nat.cast_ne_zero.2 hr.ne'
  split_ifs
  · field_simp
  · simp

end WinAvg

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) (θ : ℕ → ℝ)

/-- Experiments z along F: widths N_z, windows r_z, class windows and weights, the inputs, and their limits. -/
structure Design where
  ι : Type
  O : Type
  F : Filter ι
  N : ι → ℕ
  m : ι → ℕ
  r : ι → O → ℕ
  win : Fin (2 * M) → O
  ω : ι → Fin (2 * M) → ℝ
  X : ι → GenX.InMap
  meas : ∀ z, GenX.Meas (X z)
  weighted : ∀ z k (G : Fin (N z) → Fin k → ℝ) a (i : Fin (N z)), GenX.xin (X z) G a i =
    (if (i : ℕ) < r z (win (cls mat tr a)) then ω z (cls mat tr a) else 0) * inp σ φ k a (G i)
  reads : ∀ a (u v : Fin a → ℝ), (∀ j : Fin a, win (oppClass mat tr j) = win (cls mat tr a) → u j = v j) →
    φ a u = φ a v
  gram : ∀ a, Tendsto (fun z => ω z (cls mat tr a) ^ 2 * r z (win (cls mat tr a)) / N z) F (𝓝 1)
  dscale : ∀ k, (∃ j < k, cls mat tr j = oppClass mat tr k) →
    Tendsto (fun z => ω z (cls mat tr k) * ω z (oppClass mat tr k) * r z (win (cls mat tr k)) / N z) F (𝓝 (θ k))
  width : ∀ k, (∃ j < k, cls mat tr j = oppClass mat tr k) →
    ∃ K : ℝ, ∀ᶠ z in F, (N z : ℝ) ≤ K * r z (win (oppClass mat tr k))
  m_pos : ∀ z, 0 < m z
  m_le : ∀ z o, m z ≤ r z o
  r_le : ∀ z o, r z o ≤ N z

variable {mat tr σ φ}

/-- P76's design: one width n, unit weights, every window the full width, θ ≡ 1. -/
def squareDesign (hφ : ∀ a, Measurable (φ a)) : Design mat tr σ φ 1 where
  ι := {n : ℕ // 0 < n}
  O := Unit
  F := ⊤
  N z := z
  m z := z
  r z _ := z
  win _ := ()
  ω _ _ := 1
  X _ := rowX σ φ
  meas _ := meas_rowX hφ
  weighted z k G a i := by simp [xin_rowX]
  reads _ u v h := congrArg _ (funext fun j => h j rfl)
  gram _ := tendsto_const_nhds.congr fun z => by field_simp [z.2.ne']
  dscale _ _ := by
    rw [Pi.one_apply]
    exact tendsto_const_nhds.congr fun z => by field_simp [z.2.ne']
  width _ _ := ⟨1, Eventually.of_forall fun _ => by simp⟩
  m_pos z := z.2
  m_le _ _ := le_rfl
  r_le _ _ := le_rfl

variable {θ} (D : Design mat tr σ φ θ)

/-- The input window of instruction a: its class's window. -/
def Design.oIn (a : ℕ) : D.O := D.win (cls mat tr a)

/-- The output window of instruction a: the window of its opposite class. -/
def Design.oOut (a : ℕ) : D.O := D.win (oppClass mat tr a)

/-- κ_a = ω_a² r_a / N. -/
def Design.κ (z : D.ι) (a : ℕ) : ℝ := D.ω z (cls mat tr a) ^ 2 * D.r z (D.oIn a) / D.N z

/-- The row weights 1{i < r_a} ω_a of the inputs. -/
def Design.wt (z : D.ι) (a i : ℕ) : ℝ := if i < D.r z (D.oIn a) then D.ω z (cls mat tr a) else 0

/-- f reads only the coordinates whose output window is o. -/
def Design.Adm {k : ℕ} (o : D.O) (f : (Fin k → ℝ) → ℝ) : Prop :=
  ∀ u v : Fin k → ℝ, (∀ j : Fin k, D.oOut j = o → u j = v j) → f u = f v

open Classical in
/-- The coordinates of window o, the others set to 0. -/
def Design.mask {k : ℕ} (o : D.O) (u : Fin k → ℝ) : Fin k → ℝ := fun j => if D.oOut j = o then u j else 0

/-- Failure probabilities bounded by C/m_zˢ eventually along F. -/
def Design.RateAt (s : ℕ) (bad : D.ι → ℝ≥0∞) : Prop :=
  ∃ C : ℝ≥0∞, C ≠ ∞ ∧ ∀ᶠ z in D.F, bad z ≤ C / (D.m z : ℝ≥0∞) ^ s

/-- Failure probabilities O(m_z⁻ˢ) for every s, eventually along F. -/
def Design.Rate (bad : D.ι → ℝ≥0∞) : Prop := ∀ s, D.RateAt s bad

lemma Design.N_pos (z : D.ι) : 0 < D.N z :=
  ((D.m_pos z).trans_le (D.m_le z (D.oIn 0))).trans_le (D.r_le z _)

lemma Design.r_pos (z : D.ι) (o : D.O) : 0 < D.r z o := (D.m_pos z).trans_le (D.m_le z o)

lemma Design.rowWeighted (z : D.ι) : RowWeighted mat tr σ φ (D.X z) (D.N z) (D.wt z) :=
  ⟨fun k G a i => D.weighted z k G a i, fun a b hab => funext fun i => by rw [Design.wt, Design.wt, Design.oIn,
    Design.oIn, hab]⟩

lemma Design.oIn_eq {a b : ℕ} (h : cls mat tr a = cls mat tr b) : D.oIn a = D.oIn b := by
  rw [Design.oIn, Design.oIn, h]

lemma Design.oOut_eq {a b : ℕ} (h : cls mat tr a = cls mat tr b) : D.oOut a = D.oOut b := by
  rw [Design.oOut, Design.oOut, GenX.oppClass_eq_of_cls mat tr h]

lemma Design.oIn_opp {t k : ℕ} (h : cls mat tr t = oppClass mat tr k) : D.oIn t = D.oOut k := by
  rw [Design.oIn, Design.oOut, h]

lemma Design.oOut_opp {t k : ℕ} (h : cls mat tr t = oppClass mat tr k) : D.oOut t = D.oIn k := by
  rw [Design.oOut, Design.oIn, ← GenX.opp_of_opp mat tr h]

lemma Design.κ_eq {a b : ℕ} (h : cls mat tr a = cls mat tr b) (z : D.ι) : D.κ z a = D.κ z b := by
  rw [Design.κ, Design.κ, D.oIn_eq h, h]

/-- On its window, an input is its weight times the row-wise input. -/
lemma Design.xin_of_lt (z : D.ι) {k : ℕ} (G : Fin (D.N z) → Fin k → ℝ) {a : ℕ} {i : Fin (D.N z)}
    (hi : (i : ℕ) < D.r z (D.oIn a)) : GenX.xin (D.X z) G a i = D.ω z (cls mat tr a) * inp σ φ k a (G i) := by
  simp only [Design.oIn] at hi
  simp [D.weighted, hi]

variable {D}

lemma Design.RateAt.mono {s : ℕ} {a b : D.ι → ℝ≥0∞} (h : ∀ z, a z ≤ b z) (hb : D.RateAt s b) : D.RateAt s a :=
  let ⟨C, hC, hb⟩ := hb
  ⟨C, hC, hb.mono fun z hz => (h z).trans hz⟩

lemma Design.RateAt.add {s : ℕ} {a b : D.ι → ℝ≥0∞} (ha : D.RateAt s a) (hb : D.RateAt s b) :
    D.RateAt s fun z => a z + b z :=
  let ⟨A, hA, ha⟩ := ha
  let ⟨B, hB, hb⟩ := hb
  ⟨A + B, ENNReal.add_ne_top.2 ⟨hA, hB⟩, (ha.and hb).mono fun _ h =>
    (add_le_add h.1 h.2).trans_eq ENNReal.add_div.symm⟩

lemma Design.Rate.mono {a b : D.ι → ℝ≥0∞} (h : ∀ z, a z ≤ b z) (hb : D.Rate b) : D.Rate a :=
  fun s => (hb s).mono h

lemma Design.Rate.add {a b : D.ι → ℝ≥0∞} (ha : D.Rate a) (hb : D.Rate b) : D.Rate fun z => a z + b z :=
  fun s => (ha s).add (hb s)

lemma Design.Rate.sum {κ : Type*} (Q : Finset κ) {a : κ → D.ι → ℝ≥0∞} (h : ∀ j ∈ Q, D.Rate (a j)) :
    D.Rate fun z => ∑ j ∈ Q, a j z := by
  classical
  induction Q using Finset.induction_on with
  | empty => exact fun s => ⟨0, ENNReal.zero_ne_top, Eventually.of_forall fun _ => by simp⟩
  | insert j Q hj ih =>
    simp only [sum_insert hj]
    exact (h j (mem_insert_self j Q)).add (ih fun i hi => h i (mem_insert_of_mem hi))

/-- Probabilities that vanish eventually along F cost nothing. -/
lemma Design.rate_of_eventually {a : D.ι → ℝ≥0∞} (h : ∀ᶠ z in D.F, a z = 0) : D.Rate a :=
  fun _ => ⟨0, ENNReal.zero_ne_top, h.mono fun z hz => by simp [hz]⟩

lemma Design.rateAt_ofReal (s : ℕ) (c : ℝ) {r : D.ι → ℕ} (hr : ∀ z, D.m z ≤ r z) :
    D.RateAt s fun z => ENNReal.ofReal (c / r z ^ s) := by
  refine ⟨ENNReal.ofReal c, ENNReal.ofReal_ne_top, Eventually.of_forall fun z => ?_⟩
  have hr0 : (0 : ℝ) < r z := Nat.cast_pos.2 ((D.m_pos z).trans_le (hr z))
  dsimp only
  rw [ENNReal.ofReal_div_of_pos (by positivity), ENNReal.ofReal_pow hr0.le, ENNReal.ofReal_natCast]
  exact ENNReal.div_le_div_left (pow_le_pow_left₀ (Nat.cast_nonneg _) (Nat.cast_le.2 (hr z)) s) _

/-- Probabilities that vanish once m_z ≥ N₀ cost N₀ˢ/m_zˢ. -/
lemma Design.rate_of_ge (N₀ : ℕ) {a : D.ι → ℝ≥0∞} (h1 : ∀ z, a z ≤ 1) (h0 : ∀ z, N₀ ≤ D.m z → a z = 0) :
    D.Rate a := fun s => by
  refine ⟨(N₀ : ℝ≥0∞) ^ s, by simp, Eventually.of_forall fun z => ?_⟩
  by_cases hz : N₀ ≤ D.m z
  · simp [h0 z hz]
  · refine (h1 z).trans ((ENNReal.le_div_iff_mul_le (by simp [(D.m_pos z).ne']) (by simp)).2 ?_)
    rw [one_mul]
    exact_mod_cast pow_le_pow_left₀ (Nat.zero_le _) (not_le.1 hz).le s

variable (D)

/-- Same-class inputs: ip(x_a, x_b) = κ_a · the window average of x̃_a x̃_b over a's class window. -/
lemma Design.ip_xin (z : D.ι) {k : ℕ} (G : Fin (D.N z) → Fin k → ℝ) {a b : ℕ} (hab : cls mat tr a = cls mat tr b) :
    ip (GenX.xin (D.X z) G a) (GenX.xin (D.X z) G b)
      = D.κ z a * winAvg (D.r z (D.oIn a)) fun i => inp σ φ k a (G i) * inp σ φ k b (G i) := by
  rw [ip, div_eq_inv_mul, Design.κ, ← inv_mul_sum_window (D.r_pos z _)]
  refine congrArg _ (sum_congr rfl fun i _ => ?_)
  rw [D.weighted, D.weighted, Design.oIn, hab]
  split_ifs <;> ring

/-- Cross pairs: ip(G_t, x_a) = (ω_a r_a / N) · the window average of G_t x̃_a over a's class window. -/
lemma Design.ip_colOf (z : D.ι) {k : ℕ} (G : Fin (D.N z) → Fin k → ℝ) (t a : ℕ) :
    ip (GenX.colOf G t) (GenX.xin (D.X z) G a)
      = D.ω z (cls mat tr a) * D.r z (D.oIn a) / D.N z * winAvg (D.r z (D.oIn a)) fun i => eg (G i) t * inp σ φ k a (G i) := by
  rw [ip, div_eq_inv_mul, ← inv_mul_sum_window (D.r_pos z _)]
  refine congrArg _ (sum_congr rfl fun i _ => ?_)
  rw [D.weighted, Design.oIn]
  simp only [GenX.colOf, eg]
  ring

lemma Design.adm_inp (k a : ℕ) : D.Adm (D.oIn a) (inp σ φ k a) := fun u v h => by
  unfold inp
  split_ifs with ha
  · exact congrArg _ (D.reads a _ _ fun j hj => h _ hj)
  · rfl

lemma Design.adm_eg (k t : ℕ) : D.Adm (D.oOut t) fun u : Fin k → ℝ => eg u t := fun u v h => by
  unfold eg
  split_ifs with ht
  · exact h ⟨t, ht⟩ rfl
  · rfl

variable {D} in
lemma Design.Adm.mul {k : ℕ} {o : D.O} {f g : (Fin k → ℝ) → ℝ} (hf : D.Adm o f) (hg : D.Adm o g) :
    D.Adm o fun u => f u * g u := fun u v h => by simp only [hf u v h, hg u v h]

variable {D} in
lemma Design.Adm.pow {k : ℕ} {o : D.O} {f : (Fin k → ℝ) → ℝ} (hf : D.Adm o f) (q : ℕ) :
    D.Adm o fun u => f u ^ q := fun u v h => by simp only [hf u v h]

variable {D} in
lemma Design.Adm.sum {k : ℕ} {o : D.O} {ι : Type*} (S : Finset ι) {f : ι → (Fin k → ℝ) → ℝ}
    (hf : ∀ j ∈ S, D.Adm o (f j)) : D.Adm o fun u => ∑ j ∈ S, f j u := fun u v h =>
  sum_congr rfl fun j hj => hf j hj u v h

lemma Design.adm_mask {k : ℕ} (o : D.O) (f : (Fin k → ℝ) → ℝ) : D.Adm o fun u => f (D.mask o u) :=
  fun u v h => congrArg f (funext fun j => by
    simp only [Design.mask]
    split_ifs with hj
    exacts [h j hj, rfl])

lemma Design.Adm.mask_eq {k : ℕ} {o : D.O} {f : (Fin k → ℝ) → ℝ} (hf : D.Adm o f) (u : Fin k → ℝ) :
    f (D.mask o u) = f u :=
  hf _ _ fun j hj => by simp [Design.mask, hj]

lemma Design.norm_mask_le {k : ℕ} (o : D.O) (u : Fin k → ℝ) : ‖D.mask o u‖ ≤ ‖u‖ :=
  (pi_norm_le_iff_of_nonneg (norm_nonneg u)).2 fun j => by
    simp only [Design.mask]
    split_ifs
    exacts [norm_le_pi_norm u j, by simp]

lemma Design.measurable_mask {k : ℕ} (o : D.O) : Measurable (D.mask (k := k) o) :=
  measurable_pi_iff.2 fun j => by
    simp only [Design.mask]
    split_ifs
    exacts [measurable_pi_apply j, measurable_const]

end TensorEngine.Programs.Measurable
