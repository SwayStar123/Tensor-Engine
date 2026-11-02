/- Row averages of polynomially Lipschitz g(P, h, h', η) over one layer's rows at random parameters θ and a random
   function F: `LocPoly` pieces of the layer-m row functions and the LLN `cvP_avgUp` / `cvP_avgBot`. -/
import TensorEngine.Soundness.K1Step
import TensorEngine.Soundness.LlnKBasic
import TensorEngine.Soundness.ModelK
import TensorEngine.Soundness.RowsLln

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.Soundness

open Programs (CvP stdPi)
open Programs.Training (LocPoly memLp_of_pow_bound)

/-- The layer parameter θ = (su, 1/su', κ, 1/R, α, β', rv) inside the extended parameter (θ, P). -/
def lo7 (θ : Fin 8 → ℝ) : Fin 7 → ℝ := fun c => θ c.castSucc

lemma lo7_snoc (θ : Fin 7 → ℝ) (p : ℝ) : lo7 (Fin.snoc θ p : Fin 8 → ℝ) = θ := by
  funext c
  simp [lo7]

@[simp] lemma snoc_seven (θ : Fin 7 → ℝ) (p : ℝ) : (Fin.snoc θ p : Fin 8 → ℝ) 7 = p := by
  have := Fin.snoc_last (α := fun _ => ℝ) p θ
  exact this

section Pieces

variable {k d : ℕ} (S : Setup k d) {r : ℕ} {θs : Fin 8 → ℝ}

lemma lp_coord (c : Fin 8) {q : ℕ} : LocPolyF 8 (fun θ (_ : Fin q → ℝ) => θ c) θs :=
  (LocPoly.coord (s := c) c.2).congr fun _ _ => rfl

lemma lp_th (c : Fin 7) {q : ℕ} : LocPolyF 8 (fun θ (_ : Fin q → ℝ) => lo7 θ c) θs :=
  (LocPoly.coord (s := c) (by omega)).congr fun _ _ => rfl

lemma lp_const (c : ℝ) {q : ℕ} : LocPolyF 8 (fun _ (_ : Fin q → ℝ) => c) θs := LocPoly.const c

lemma lp_comp {q : ℕ} {F : (Fin 8 → ℝ) → (Fin q → ℝ) → ℝ} (hF : LocPolyF 8 F θs) {φ : ℝ → ℝ} {K : NNReal}
    (hφ : LipschitzWith K φ) : LocPolyF 8 (fun θ x => φ (F θ x)) θs :=
  LocPoly.comp (φ := φ) (L := K) hF fun x y => lip_abs hφ x y

lemma lp_x (j : Fin 3) : LocPolyF 8 (fun _ (x : Fin 3 → ℝ) => x j) θs :=
  LocPoly.of_row (measurable_pi_apply j) zero_le_one 1 fun w => by
    rw [one_mul, pow_one, ← Real.norm_eq_abs]
    linarith [norm_le_pi_norm w j]

lemma lp_eta : LocPolyF 8 (fun _ (r : Fin (d + 1) → ℝ) => r (Fin.last d)) θs :=
  LocPoly.of_row (measurable_pi_apply _) zero_le_one 1 fun w => by
    rw [one_mul, pow_one, ← Real.norm_eq_abs]
    linarith [norm_le_pi_norm w (Fin.last d)]

/-! ### Layer-(u+1) rows -/

variable (u : Fin (k - 1))

lemma lp_hUp : LocPolyF 8 (fun θ w => hUp S u (lo7 θ) w) θs :=
  (((lp_const (S.c (hidL u, .sigma))).mul (lp_th 0)).mul (lp_x 0)).congr fun _ _ => rfl

lemma lp_tUp (hS : Hyp S) : LocPolyF 8 (fun θ w => tUp S u (lo7 θ) w) θs := by
  obtain ⟨K, hK⟩ := hS.lip
  obtain ⟨K', hK'⟩ := hS.lipDeriv
  have hh := lp_hUp S u (θs := θs)
  exact (((lp_comp hh hK').mul ((lp_x 1).add (((lp_th 2).mul (lp_comp hh hK)).mul (lp_th 1)))).mul
    (lp_th 3)).congr fun _ _ => rfl

lemma lp_h'Up (hS : Hyp S) {Fl : ℝ → ℝ} {L : NNReal} (hFl : LipschitzWith L Fl) :
    LocPolyF 8 (fun θ w => h'Up S u (lo7 θ) Fl w) θs := by
  have ht := lp_tUp S u hS (θs := θs)
  exact (((lp_const (S.c (hidL u, .sigma))).mul ((((((lp_th 4).mul (lp_th 0)).mul (lp_x 0)).add
    ((lp_th 5).mul ht)).add ((lp_th 6).mul (lp_x 2))))).sub
    ((lp_const (S.c (hidL u, .mu))).mul (lp_comp ht hFl))).congr fun _ _ => rfl


/-! ### Layer-0 rows -/

lemma lp_hRow (hS : Hyp S) : LocPolyF 8 (fun _ (r : Fin (d + 1) → ℝ) => hRowK S r) θs := by
  have hc := (hS.consts (0, .sigma)).le
  refine LocPoly.of_row (hRowK_cont S).measurable (C := S.c (0, .sigma) * ∑ a, |S.x a|) (by positivity) 1
    fun r => ?_
  refine (abs_hRowK_le S hS r).trans ?_
  have : 0 ≤ S.c (0, .sigma) * ∑ a, |S.x a| := by positivity
  rw [pow_one]
  nlinarith [norm_nonneg r]

lemma lp_tBot (hS : Hyp S) : LocPolyF 8 (fun θ (r : Fin (d + 1) → ℝ) => tBot S (lo7 θ) r) θs := by
  obtain ⟨K, hK⟩ := hS.lip
  obtain ⟨K', hK'⟩ := hS.lipDeriv
  have hh := lp_hRow S hS (θs := θs)
  exact (((lp_comp hh hK').mul (lp_eta.add (((lp_th 2).mul (lp_comp hh hK)).mul (lp_th 1)))).mul
    (lp_th 3)).congr fun _ _ => rfl

lemma lp_h'Bot (hS : Hyp S) (σ : ℝ) :
    LocPolyF 8 (fun θ (r : Fin (d + 1) → ℝ) => h'Bot S σ (lo7 θ) r) θs := by
  obtain ⟨K, hK⟩ := lamK_lip S hS
  exact ((lp_hRow S hS).sub ((lp_comp (lp_tBot S hS) hK).const_mul σ)).congr fun _ _ => rfl

end Pieces

section UpEngine

variable {k d : ℕ} (S : Setup k d) (u : Fin (k - 1)) (g : ℝ → ℝ → ℝ → ℝ → ℝ)

/-- The test function on a layer-(u+1) row at the extended parameter θ and function f. -/
def upΨ (θ : Fin 8 → ℝ) (f : ℝ → ℝ) (x : Fin 3 → ℝ) : ℝ :=
  g (θ (Fin.last 7)) (hUp S u (lo7 θ) x) (h'Up S u (lo7 θ) f x) (x 1)

variable {S u g}

lemma lp_upΨ (hS : Hyp S) (hg : PolyLip4 g) {Fl : ℝ → ℝ} {L : NNReal} (hFl : LipschitzWith L Fl)
    (θs : Fin 8 → ℝ) : LocPolyF 8 (fun θ x => upΨ S u g θ Fl x) θs :=
  LocPoly.comp4 hg (lp_coord (Fin.last 7)) (lp_hUp S u) (lp_h'Up S u hS hFl) (lp_x 1)

/-- `Ψ θ f` is Lipschitz in `f` near `Fl` (closeness at most one) with an L² constant. -/
lemma upΨ_lipF (hS : Hyp S) (hg : PolyLip4 g) {Fl : ℝ → ℝ} {L : NNReal} (hFl : LipschitzWith L Fl)
    (θs : Fin 8 → ℝ) : ∃ K₂ : (Fin 3 → ℝ) → ℝ, MemLp K₂ 2 (stdPi 3) ∧ ∀ θ f x δ, ‖θ - θs‖ ≤ 1 → 0 ≤ δ → δ ≤ 1 →
      (∀ t, |f t - Fl t| ≤ δ * (1 + |t|)) → |upΨ S u g θ f x - upΨ S u g θ Fl x| ≤ δ * K₂ x := by
  obtain ⟨Lg, pg, hLg⟩ := hg
  have hZ : LocPolyF 8 (fun θ x => |θ (Fin.last 7)| + |hUp S u (lo7 θ) x| + |h'Up S u (lo7 θ) Fl x| + |x 1| +
      |tUp S u (lo7 θ) x|) θs :=
    (((((lp_comp (lp_coord (Fin.last 7)) lipschitzWith_abs).add (lp_comp (lp_hUp S u) lipschitzWith_abs)).add
      (lp_comp (lp_h'Up S u hS hFl) lipschitzWith_abs)).add (lp_comp (lp_x 1) lipschitzWith_abs)).add
      (lp_comp (lp_tUp S u hS) lipschitzWith_abs))
  obtain ⟨Cz, hCz, qz, hb⟩ := hZ.bound
  set cμ := |S.c (hidL u, .mu)| with hcμ
  have hcμ0 : 0 ≤ cμ := abs_nonneg _
  set C' := |Lg| * (2 + cμ) ^ pg * cμ * (1 + Cz) ^ (pg + 1) with hC'
  have hC'0 : 0 ≤ C' := by positivity
  refine ⟨fun x => C' * (1 + ‖x‖) ^ (qz * (pg + 1)),
    memLp_of_pow_bound (by fun_prop) hC'0 (qz * (pg + 1)) fun x => ?_, ?_⟩
  · rw [abs_of_nonneg (by positivity)]
  intro θ f x δ hθ hδ0 hδ1 hf
  have hN1 : 1 ≤ 1 + ‖x‖ := by linarith [norm_nonneg x]
  have hz := hb θ x hθ
  generalize hZdef : |θ (Fin.last 7)| + |hUp S u (lo7 θ) x| + |h'Up S u (lo7 θ) Fl x| + |x 1| +
    |tUp S u (lo7 θ) x| = Z at hz
  have hZ0 : 0 ≤ Z := by
    rw [← hZdef]
    positivity
  rw [abs_of_nonneg hZ0] at hz
  have eP : |θ (Fin.last 7)| ≤ Z := by
    rw [← hZdef]
    linarith [abs_nonneg (hUp S u (lo7 θ) x), abs_nonneg (h'Up S u (lo7 θ) Fl x), abs_nonneg (x 1),
      abs_nonneg (tUp S u (lo7 θ) x)]
  have eh : |hUp S u (lo7 θ) x| ≤ Z := by
    rw [← hZdef]
    linarith [abs_nonneg (θ (Fin.last 7)), abs_nonneg (h'Up S u (lo7 θ) Fl x), abs_nonneg (x 1),
      abs_nonneg (tUp S u (lo7 θ) x)]
  have eA : |h'Up S u (lo7 θ) Fl x| ≤ Z := by
    rw [← hZdef]
    linarith [abs_nonneg (θ (Fin.last 7)), abs_nonneg (hUp S u (lo7 θ) x), abs_nonneg (x 1),
      abs_nonneg (tUp S u (lo7 θ) x)]
  have eη : |x 1| ≤ Z := by
    rw [← hZdef]
    linarith [abs_nonneg (θ (Fin.last 7)), abs_nonneg (hUp S u (lo7 θ) x), abs_nonneg (h'Up S u (lo7 θ) Fl x),
      abs_nonneg (tUp S u (lo7 θ) x)]
  have et : |tUp S u (lo7 θ) x| ≤ Z := by
    rw [← hZdef]
    linarith [abs_nonneg (θ (Fin.last 7)), abs_nonneg (hUp S u (lo7 θ) x), abs_nonneg (h'Up S u (lo7 θ) Fl x),
      abs_nonneg (x 1)]
  have hAA : h'Up S u (lo7 θ) f x - h'Up S u (lo7 θ) Fl x =
      -(S.c (hidL u, .mu)) * (f (tUp S u (lo7 θ) x) - Fl (tUp S u (lo7 θ) x)) := by
    simp only [h'Up]
    ring
  have hdA : |h'Up S u (lo7 θ) f x - h'Up S u (lo7 θ) Fl x| ≤ cμ * (δ * (1 + Z)) := by
    rw [hAA, abs_mul, abs_neg]
    calc _ ≤ cμ * (δ * (1 + |tUp S u (lo7 θ) x|)) := mul_le_mul_of_nonneg_left (hf _) hcμ0
      _ ≤ _ := by gcongr
  have hdA1 : cμ * (δ * (1 + Z)) ≤ cμ * (1 + Z) := by
    gcongr
    nlinarith
  have hA1 : |h'Up S u (lo7 θ) f x| ≤ Z + cμ * (1 + Z) := by
    calc _ = |h'Up S u (lo7 θ) Fl x + (h'Up S u (lo7 θ) f x - h'Up S u (lo7 θ) Fl x)| := by
          congr 1
          ring
      _ ≤ |h'Up S u (lo7 θ) Fl x| + |h'Up S u (lo7 θ) f x - h'Up S u (lo7 θ) Fl x| := abs_add_le _ _
      _ ≤ _ := by linarith
  have hM1 : 0 ≤ Z + cμ * (1 + Z) := by positivity
  have hn1 : ‖(![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) f x, x 1] : Fin 4 → ℝ)‖ ≤ Z + cμ * (1 + Z) :=
    vec4_norm_le' hM1 (eP.trans (by nlinarith)) (eh.trans (by nlinarith)) hA1 (eη.trans (by nlinarith))
  have hn0 : ‖(![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) Fl x, x 1] : Fin 4 → ℝ)‖ ≤ Z :=
    vec4_norm_le' hZ0 eP eh eA eη
  have hnd : ‖(![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) f x, x 1] : Fin 4 → ℝ) -
      ![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) Fl x, x 1]‖ ≤ cμ * (δ * (1 + Z)) := by
    have : (![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) f x, x 1] : Fin 4 → ℝ) -
        ![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) Fl x, x 1] =
        ![0, 0, h'Up S u (lo7 θ) f x - h'Up S u (lo7 θ) Fl x, 0] := by
      ext i
      fin_cases i <;> simp
    rw [this]
    have hM : 0 ≤ cμ * (δ * (1 + Z)) := by positivity
    exact vec4_norm_le' hM (by simpa using hM) (by simpa using hM) hdA (by simpa using hM)
  have h1 := hLg.abs_const (![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) f x, x 1])
    (![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) Fl x, x 1])
  have hs : 1 + ‖(![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) f x, x 1] : Fin 4 → ℝ)‖ +
      ‖(![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) Fl x, x 1] : Fin 4 → ℝ)‖ ≤ (2 + cμ) * (1 + Z) := by
    nlinarith
  have hNz : 1 ≤ (1 + ‖x‖) ^ qz := one_le_pow₀ hN1
  have hZ1 : 1 + Z ≤ (1 + Cz) * (1 + ‖x‖) ^ qz := by nlinarith
  have hpow : ((1 + Cz) * (1 + ‖x‖) ^ qz) ^ (pg + 1) = (1 + Cz) ^ (pg + 1) * (1 + ‖x‖) ^ (qz * (pg + 1)) := by
    rw [mul_pow, ← pow_mul]
  show |g _ _ _ _ - g _ _ _ _| ≤ _
  calc _ ≤ |Lg| * (1 + ‖(![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) f x, x 1] : Fin 4 → ℝ)‖ +
        ‖(![θ (Fin.last 7), hUp S u (lo7 θ) x, h'Up S u (lo7 θ) Fl x, x 1] : Fin 4 → ℝ)‖) ^ pg * ‖_‖ := h1
    _ ≤ |Lg| * ((2 + cμ) * (1 + Z)) ^ pg * (cμ * (δ * (1 + Z))) := by gcongr
    _ = δ * (|Lg| * (2 + cμ) ^ pg * cμ * (1 + Z) ^ (pg + 1)) := by
        rw [mul_pow]
        ring
    _ ≤ δ * (|Lg| * (2 + cμ) ^ pg * cμ * ((1 + Cz) * (1 + ‖x‖) ^ qz) ^ (pg + 1)) := by gcongr
    _ = δ * (C' * (1 + ‖x‖) ^ (qz * (pg + 1))) := by
      rw [hpow, hC']
      ring

end UpEngine

section Engines

variable {k d : ℕ} (S : Setup k d)

lemma snoc_cvP {Ω : ℕ → Type*} [∀ n, MeasurableSpace (Ω n)] {μ : ∀ n, Measure (Ω n)}
    {θ : ∀ n, Ω n → Fin 7 → ℝ} {θs : Fin 7 → ℝ} {P : ∀ n, Ω n → ℝ} {ps : ℝ}
    (hθ : ∀ c, CvP μ (fun n ω => θ n ω c) (θs c)) (hP : CvP μ P ps) :
    ∀ c, CvP μ (fun n ω => (Fin.snoc (θ n ω) (P n ω) : Fin 8 → ℝ) c) ((Fin.snoc θs ps : Fin 8 → ℝ) c) := by
  intro c
  refine Fin.lastCases ?_ (fun c => ?_) c
  · simp only [Fin.snoc_last]
    exact hP
  · simp only [Fin.snoc_castSucc]
    exact hθ c

/-- The row average of a pseudo-Lipschitz g at random parameters (θ, P) and a random function F on layer u + 1's
    rows (F → Fl in the weighted sup norm, Fl Lipschitz). -/
theorem cvP_avgUp (hS : Hyp S) (u : Fin (k - 1)) {g : ℝ → ℝ → ℝ → ℝ → ℝ} (hg : PolyLip4 g) {Fl : ℝ → ℝ} {L : NNReal}
    (hFl : LipschitzWith L Fl) {θs : Fin 7 → ℝ} {ps : ℝ} {θ : ∀ n, RowsK k d n → Fin 7 → ℝ}
    {P : ∀ n, RowsK k d n → ℝ} {F : ∀ n, RowsK k d n → ℝ → ℝ}
    (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) (hP : CvP (rowsLaw k d) P ps)
    (hF : SupCvP (rowsLaw k d) F Fl) :
    CvP (rowsLaw k d) (fun n Q => (∑ i, g (P n Q) (hUp S u (θ n Q) (Q.2 u i))
        (h'Up S u (θ n Q) (F n Q) (Q.2 u i)) (Q.2 u i 1)) / n)
      (∫ w, g ps (hUp S u θs w) (h'Up S u θs Fl w) (w 1) ∂stdPi 3) := by
  obtain ⟨K₂, hK₂, hlip⟩ := upΨ_lipF hS hg hFl (Fin.snoc θs ps)
  have h := cvP_upAvgLoc (k := k) (d := d) u (Ψ := upΨ S u g) (θs := Fin.snoc θs ps) (Fl := Fl)
    (lp_upΨ hS hg hFl _) hK₂ hlip (θ := fun n Q => Fin.snoc (θ n Q) (P n Q)) (F := F) (snoc_cvP hθ hP) hF
  simpa [upΨ, lo7_snoc, snoc_seven] using h

/-- The test function on a layer-0 row at the extended parameter θ. -/
def botΨ (σ : ℝ) (g : ℝ → ℝ → ℝ → ℝ → ℝ) (θ : Fin 8 → ℝ) (r : Fin (d + 1) → ℝ) : ℝ :=
  g (θ (Fin.last 7)) (hRowK S r) (h'Bot S σ (lo7 θ) r) (r (Fin.last d))

/-- The row average of a pseudo-Lipschitz g at random parameters (θ, P) on layer 0's rows. -/
theorem cvP_avgBot (hS : Hyp S) (σ : ℝ) {g : ℝ → ℝ → ℝ → ℝ → ℝ} (hg : PolyLip4 g) {θs : Fin 7 → ℝ} {ps : ℝ}
    {θ : ∀ n, RowsK k d n → Fin 7 → ℝ} {P : ∀ n, RowsK k d n → ℝ}
    (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) (hP : CvP (rowsLaw k d) P ps) :
    CvP (rowsLaw k d) (fun n Q => (∑ j, g (P n Q) (hRowK S (Q.1 j)) (h'Bot S σ (θ n Q) (Q.1 j))
        (Q.1 j (Fin.last d))) / n)
      (∫ r, g ps (hRowK S r) (h'Bot S σ θs r) (r (Fin.last d)) ∂stdPi (d + 1)) := by
  have hΨ : LocPolyF 8 (botΨ S σ g) (Fin.snoc θs ps) :=
    LocPoly.comp4 hg (lp_coord (Fin.last 7)) (lp_hRow S hS) (lp_h'Bot S hS σ) lp_eta
  have h := cvP_botAvg (k := k) (d := d) hΨ (θ := fun n Q => Fin.snoc (θ n Q) (P n Q)) (snoc_cvP hθ hP)
  simpa [botΨ, lo7_snoc, snoc_seven] using h

/-- Layer u + 1's row average of a function of θ (the first seven parameters) and the row. -/
theorem cvP_avgUp0 (u : Fin (k - 1)) {Ψ : (Fin 7 → ℝ) → (Fin 3 → ℝ) → ℝ} {θs : Fin 7 → ℝ}
    (hΨ : LocPolyF 8 (fun θ x => Ψ (lo7 θ) x) (Fin.snoc θs 0)) {θ : ∀ n, RowsK k d n → Fin 7 → ℝ}
    (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) :
    CvP (rowsLaw k d) (fun n Q => (∑ i, Ψ (θ n Q) (Q.2 u i)) / n) (∫ x, Ψ θs x ∂stdPi 3) := by
  have h := cvP_upAvg0 (k := k) (d := d) u hΨ (θ := fun n Q => Fin.snoc (θ n Q) 0)
    (snoc_cvP hθ (CvP.const 0))
  simpa [lo7_snoc] using h

/-- Layer 0's row average of a function of θ (the first seven parameters) and the row. -/
theorem cvP_avgBot0 {Ψ : (Fin 7 → ℝ) → (Fin (d + 1) → ℝ) → ℝ} {θs : Fin 7 → ℝ}
    (hΨ : LocPolyF 8 (fun θ r => Ψ (lo7 θ) r) (Fin.snoc θs 0)) {θ : ∀ n, RowsK k d n → Fin 7 → ℝ}
    (hθ : ∀ c, CvP (rowsLaw k d) (fun n Q => θ n Q c) (θs c)) :
    CvP (rowsLaw k d) (fun n Q => (∑ j, Ψ (θ n Q) (Q.1 j)) / n) (∫ x, Ψ θs x ∂stdPi (d + 1)) := by
  have h := cvP_botAvg (k := k) (d := d) hΨ (θ := fun n Q => Fin.snoc (θ n Q) 0) (snoc_cvP hθ (CvP.const 0))
  simpa [lo7_snoc] using h

end Engines

end TensorEngine.Soundness
