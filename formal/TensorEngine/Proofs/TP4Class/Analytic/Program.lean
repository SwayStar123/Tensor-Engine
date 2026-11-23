import TensorEngine.Proofs.NoRank.Initial.Master
import TensorEngine.Proofs.TP4Class.Analytic.Observables
import TensorEngine.Proofs.Programs.General.X.MlpT
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.Linarith

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter MeasureTheory Programs Programs.NoRank Programs.NoRank.Initial
open scoped Interval Topology

variable {k d : ℕ}

inductive Register (d : ℕ) where
  | scale (exponent : ℝ) (nonnegative : 0 ≤ exponent)
  | initial (ξ : Input d)

def Register.value (N : Network k d) : Register d → Statistic k d
  | .scale e _ => fun n _ => widthScale n e
  | .initial ξ => initialLogit N ξ

/-- An exact NETSOR⊤⁺ readout, with only width powers and untrained logits as external scalars. -/
def Represented (N : Network k d) (s : Statistic k d) : Prop :=
  ∃ (m K : ℕ) (a : Fin m → Register d) (P : Program k (d + 1) m) (o : Readout m (d + 1) K),
    (∀ j, Joint (P.input j)) ∧ (∀ j, Joint (P.ψ j) ∨ ParameterOnly (P.ψ j)) ∧ o.Regular ∧
    ∀ n, 0 < n → ∀ z, s n z = P.eval o (fun i => (a i).value N n z) z

def prefixRate (p : AbcParam (k + 1)) (l : Layer k) : ℝ :=
  (Finset.univ.filter (· ≤ l)).inf' ⟨l, by simp⟩ p.layerR

def normalized (s : Statistic k d) (e : ℝ) : Statistic k d :=
  fun n z => s n z / widthScale n e

abbrev Rows (k d : ℕ) := (n : ℕ) → Draw k d n → Fin n → ℝ

def EncodedRows (N : Network k d) (v : Rows k d) : Prop :=
  ∃ (m K : ℕ) (a : Fin m → Register d) (P : Program k (d + 1) m) (f : Test m (d + 1) K),
    (∀ j, Joint (P.input j)) ∧ (∀ j, Joint (P.ψ j) ∨ ParameterOnly (P.ψ j)) ∧ Joint f ∧
    ∀ n, 0 < n → ∀ z i, let c := fun j => (a j).value N n z
      v n z i = f (Fin.append c (fun j : Fin (K+1) => P.momentAt K c z j.val))
        (Fin.append (z.1 i) (P.rows K c z i))

variable (N : Network k d)

/-- A coordinate restriction preserves joint regularity. -/
private theorem joint_reindex {a b A B : ℕ} {f : (Fin a → ℝ) → (Fin b → ℝ) → ℝ}
    (hf : Joint f) (e : Fin a → Fin A) (g : Fin b → Fin B) :
    Joint (fun c u => f (c ∘ e) (u ∘ g)) := by
  obtain ⟨C, p, hf⟩ := hf
  let idx : Fin (a + b) → Fin (A + B) :=
    Fin.append (fun i => Fin.castAdd B (e i)) (fun i => Fin.natAdd A (g i))
  have h := LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0) (F := fun i _ x => x (idx i))
    (fun i => GenX.plx_coord (idx i))
  simpa only [Joint, stacked, Function.comp_apply, idx, Fin.append_left, Fin.append_right]
    using h.pl_at

/-- Select the earlier moments in a tape segment. -/
private def segmentIndex (offset : ℕ) {a A : ℕ} (h : offset + a ≤ A) (i : Fin a) :
    Fin A := ⟨offset + i.val, by omega⟩

/-- Route a segment's initial registers and moments into the enclosing tape. -/
private def scalarIndex {r R a A : ℕ} (e : Fin r → Fin R) (offset : ℕ)
    (h : offset + a ≤ A) : Fin (r + a) → Fin (R + A) :=
  Fin.append (fun i => Fin.castAdd A (e i)) (fun i => Fin.natAdd R (segmentIndex offset h i))

/-- Initial vector columns are shared across tape segments. -/
private def rowIndex (D offset : ℕ) {b B : ℕ} (h : offset + b ≤ B) :
    Fin (D + b) → Fin (D + B) :=
  scalarIndex (id : Fin D → Fin D) offset h

/-- Project an evaluated scalar context. -/
private theorem scalarIndex_append {r R a A : ℕ} (e : Fin r → Fin R) (offset : ℕ)
    (h : offset + a ≤ A) (c : Fin R → ℝ) (m : Fin A → ℝ) :
    Fin.append c m ∘ scalarIndex e offset h =
      Fin.append (c ∘ e) (m ∘ segmentIndex offset h) := by
  funext i
  induction i using Fin.addCases with
  | left j => simp only [Function.comp_apply, scalarIndex, Fin.append_left]
  | right j => simp only [Function.comp_apply, scalarIndex, Fin.append_right]

/-- Evaluate a local kernel on its segment of the enclosing context. -/
private def segmentKernel {r R D a b A B : ℕ} (e : Fin r → Fin R) (offset : ℕ)
    (ha : offset + a ≤ A) (hb : offset + b ≤ B)
    (f : (Fin (r + a) → ℝ) → (Fin (D + b) → ℝ) → ℝ) :
    (Fin (R + A) → ℝ) → (Fin (D + B) → ℝ) → ℝ :=
  fun c u => f (c ∘ scalarIndex e offset ha) (u ∘ rowIndex D offset hb)

/-- The segment's moments depend only on its own projected rows and registers. -/
private theorem segment_moments {M D r R H n : ℕ} (P : Program M D r) (Q : Program M D R)
    (e : Fin r → Fin R) (offset : ℕ) (c : Fin R → ℝ) (z : Programs.NoRank.Initial.Draw M D n)
    (hψ : ∀ b ≤ H, Q.ψ (offset + b) =
      segmentKernel e offset (le_refl _) (le_refl _) (P.ψ b))
    (hrows : ∀ i j, Q.rows (offset + H) c z i (segmentIndex offset (le_refl _) j) =
      P.rows H (c ∘ e) z i j) {b : ℕ} (hb : b ≤ H) :
    Q.momentAt (offset + H) c z (offset + b) = P.momentAt H (c ∘ e) z b := by
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    have hB : offset + b ≤ offset + H := Nat.add_le_add_left hb offset
    rw [IV.momV_eq (ψ := fixed Q.ψ c) z.1 (Q.rows (offset + H) c z) (offset + b),
      dif_pos hB, IV.momV_eq (ψ := fixed P.ψ (c ∘ e)) z.1 (P.rows H (c ∘ e) z) b,
      dif_pos hb]
    apply congrArg (fun S : ℝ => S / n)
    apply Finset.sum_congr rfl
    intro i _
    simp only [fixed, hψ b hb, segmentKernel, rowIndex, scalarIndex_append, Function.comp_id]
    congr 1
    · apply congrArg (Fin.append (c ∘ e))
      funext j
      exact ih j.val j.isLt (Nat.le_trans (Nat.le_of_lt j.isLt) hb)
    · apply congrArg (Fin.append (z.1 i))
      funext j
      exact hrows i (Fin.castLE hb j)

/-- Replay a segment without changing any matrix index, orientation or multiplier. -/
private theorem segment_rows {M D r R H n : ℕ} (P : Program M D r) (Q : Program M D R)
    (e : Fin r → Fin R) (offset : ℕ) (c : Fin R → ℝ) (z : Programs.NoRank.Initial.Draw M D n)
    (hψ : ∀ b ≤ H, Q.ψ (offset + b) =
      segmentKernel e offset (le_refl _) (le_refl _) (P.ψ b))
    (hstep : ∀ b < H, Q.matIndex (offset + b) = P.matIndex b ∧
      Q.tr (offset + b) = P.tr b ∧ Q.σ (offset + b) = P.σ b ∧
      Q.input (offset + b) = segmentKernel e offset (le_refl _) (le_refl _) (P.input b)) :
    ∀ i j, Q.rows (offset + H) c z i (segmentIndex offset (le_refl _) j) =
      P.rows H (c ∘ e) z i j := by
  suffices ∀ b ≤ H, ∀ i j, Q.rows (offset + b) c z i (segmentIndex offset (le_refl _) j) =
      P.rows b (c ∘ e) z i j from this H le_rfl
  intro b
  induction b with
  | zero => exact fun _ _ j => Fin.elim0 j
  | succ b ih =>
    intro hb i j
    have hle : b ≤ H := Nat.le_trans (Nat.le_succ b) hb
    obtain ⟨hm, ht, hσ, hφ⟩ := hstep b (Nat.lt_of_succ_le hb)
    have hx :
        IV.inpV Q.σ (fixed Q.input c) (fixed Q.ψ c) z.1 (Q.rows (offset + b) c z) =
        IV.inpV P.σ (fixed P.input (c ∘ e)) (fixed P.ψ (c ∘ e)) z.1 (P.rows b (c ∘ e) z) := by
      funext v
      have hs :
          (fun j : Fin (offset + b) => Q.momentAt (offset + b) c z j.val) ∘
              segmentIndex offset (le_refl _) =
            (fun j : Fin b => P.momentAt b (c ∘ e) z j.val) := by
        funext j
        exact segment_moments P Q e offset c z (fun a ha => hψ a (ha.trans hle))
          (ih hle) (Nat.le_of_lt j.isLt)
      have hr :
          Q.rows (offset + b) c z v ∘ segmentIndex offset (le_refl _) =
            P.rows b (c ∘ e) z v := funext (ih hle v)
      simp only [IV.inpV, fixed, hσ, hφ, segmentKernel, rowIndex, scalarIndex_append,
        Function.comp_id, hs, hr]
    refine Fin.lastCases ?_ (fun j => ?_) j
    · change Q.rows ((offset + b) + 1) c z i (Fin.last (offset + b)) =
        P.rows (b + 1) (c ∘ e) z i (Fin.last b)
      simp only [IV.gvarsV, Fin.snoc_last, hm, ht, hx]
    · change Q.rows ((offset + b) + 1) c z i (segmentIndex offset (le_refl _) j).castSucc =
        P.rows (b + 1) (c ∘ e) z i j.castSucc
      simpa only [IV.gvarsV, Fin.snoc_castSucc] using ih hle i j

/-- Carry a row projection through a longer evaluation of the same tape. -/
private theorem rows_prefix {M D r n : ℕ} (P : Program M D r) (c : Fin r → ℝ)
    (z : Programs.NoRank.Initial.Draw M D n) {b H : ℕ} (h : b ≤ H) (i : Fin n) (j : Fin b) :
    P.rows H c z i (Fin.castLE h j) = P.rows b c z i j := by
  induction H with
  | zero => exact Fin.elim0 (Fin.castLE h j)
  | succ H ih =>
    by_cases he : b = H + 1
    · subst b
      rfl
    · have h' : b ≤ H := by omega
      change P.rows (H + 1) c z i (Fin.castLE h' j).castSucc = _
      simpa only [IV.gvarsV, Fin.snoc_castSucc] using ih h'

/-- The enclosing horizon does not alter earlier moments. -/
private theorem moments_prefix {M D r n : ℕ} (P : Program M D r) (c : Fin r → ℝ)
    (z : Programs.NoRank.Initial.Draw M D n) {b H j : ℕ} (h : b ≤ H) (hj : j ≤ b) :
    P.momentAt H c z j = P.momentAt b c z j := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    rw [IV.momV_eq (ψ := fixed P.ψ c) z.1 (P.rows H c z) j, dif_pos (hj.trans h),
      IV.momV_eq (ψ := fixed P.ψ c) z.1 (P.rows b c z) j, dif_pos hj]
    apply congrArg (fun S : ℝ => S / n)
    apply Finset.sum_congr rfl
    intro i _
    have hm : (fun v : Fin j => P.momentAt H c z v.val) =
        (fun v : Fin j => P.momentAt b c z v.val) :=
      funext fun v => ih v.val v.isLt (Nat.le_trans (Nat.le_of_lt v.isLt) hj)
    have hr : (fun v : Fin j => P.rows H c z i (Fin.castLE (hj.trans h) v)) =
        (fun v : Fin j => P.rows b c z i (Fin.castLE hj v)) :=
      funext fun v => rows_prefix P c z h i (Fin.castLE hj v)
    rw [hm, hr]

/-- Append a second tape after the first tape's terminal moment. -/
private def joinTapes {M D r s : ℕ} (P : Program M D r) (Q : Program M D s)
    (offset : ℕ) : Program M D (r + s) where
  mat j := if j < offset then P.mat j else Q.mat (j - offset)
  tr j := if j < offset then P.tr j else Q.tr (j - offset)
  σ j := if j < offset then P.σ j else Q.σ (j - offset)
  φ j := if h : j < offset then
    segmentKernel (Fin.castAdd s) 0 (by omega) (by omega) (P.φ j)
    else segmentKernel (Fin.natAdd r) offset (by omega) (by omega) (Q.φ (j - offset))
  ψ j := if h : j < offset then
    segmentKernel (Fin.castAdd s) 0 (by omega) (by omega) (P.ψ j)
    else segmentKernel (Fin.natAdd r) offset (by omega) (by omega) (Q.ψ (j - offset))

/-- Select the input kernel of the active segment. -/
private theorem joinTapes_input {M D r s : ℕ} (P : Program M D r) (Q : Program M D s)
    (offset j : ℕ) :
    (joinTapes P Q offset).input j = if h : j < offset then
      segmentKernel (Fin.castAdd s) 0 (by omega) (by omega) (P.input j)
      else segmentKernel (Fin.natAdd r) offset (by omega) (by omega) (Q.input (j - offset)) := by
  by_cases hj : j < offset
  · cases hm : P.mat j <;> simp [Program.input, joinTapes, hj, hm, segmentKernel]
  · cases hm : Q.mat (j - offset) <;> simp [Program.input, joinTapes, hj, hm, segmentKernel]

/-- Moving a kernel preserves either allowed form of moment regularity. -/
private theorem segment_regular {r R D b B : ℕ} (e : Fin r → Fin R) (offset : ℕ)
    (h : offset + b ≤ B) {f : Kernel r D b} (hf : Joint f ∨ ParameterOnly f) :
    Joint (segmentKernel e offset h h f) ∨ ParameterOnly (segmentKernel e offset h h f) := by
  rcases hf with hf | ⟨F, hF, hf⟩
  · exact Or.inl (joint_reindex hf _ _)
  · exact Or.inr ⟨fun c => F (c ∘ scalarIndex e offset h),
      hF.comp (continuous_pi fun _ => continuous_apply _), fun c u => hf _ _⟩

/-- Apply a jointly regular binary map to two exactly encoded rows. -/
private theorem encoded_zip (v w : Rows k d) (hv : EncodedRows N v) (hw : EncodedRows N w)
    (F : ℝ → ℝ → ℝ)
    (hF : ∀ (m : ℕ) (f g : (Fin m → ℝ) → ℝ), GenX.Plx f → GenX.Plx g →
      GenX.Plx (fun x => F (f x) (g x))) :
    EncodedRows N (fun n z i => F (v n z i) (w n z i)) := by
  obtain ⟨r, K, a, P, f, hP, hPψ, hf, ev⟩ := hv
  obtain ⟨s, L, b, Q, g, hQ, hQψ, hg, ew⟩ := hw
  let R := joinTapes P Q (K + 1)
  let H := K + 1 + L
  let f' : Test (r + s) (d + 1) H :=
    segmentKernel (Fin.castAdd s) 0 (by dsimp [H]; omega) (by dsimp [H]; omega) f
  let g' : Test (r + s) (d + 1) H :=
    segmentKernel (Fin.natAdd r) (K + 1) (by dsimp [H]; omega) (by dsimp [H]; omega) g
  refine ⟨r + s, H, Fin.append a b, R, fun c u => F (f' c u) (g' c u), ?_, ?_, ?_, ?_⟩
  · intro j
    dsimp only [R]
    rw [joinTapes_input]
    by_cases hj : j < K + 1
    · rw [dif_pos hj]
      exact joint_reindex (hP j) _ _
    · rw [dif_neg hj]
      exact joint_reindex (hQ (j - (K + 1))) _ _
  · intro j
    by_cases hj : j < K + 1
    · simpa only [R, joinTapes, dif_pos hj] using
        segment_regular (B := j) (Fin.castAdd s) 0 (by omega) (hPψ j)
    · simpa only [R, joinTapes, dif_neg hj] using
        segment_regular (B := j) (Fin.natAdd r) (K + 1) (by omega) (hQψ (j - (K + 1)))
  · have hregular₁ : Joint f' := joint_reindex hf _ _
    have hregular₂ : Joint g' := joint_reindex hg _ _
    obtain ⟨C₁, p₁, h₁⟩ := hregular₁
    obtain ⟨C₂, p₂, h₂⟩ := hregular₂
    exact (hF _ _ _ (LocPL.of_pl h₁) (LocPL.of_pl h₂)).pl
  · intro n hn z i
    dsimp only
    let c := Fin.append (fun j => (a j).value N n z) (fun j => (b j).value N n z)
    have hc : (fun j => ((Fin.append a b) j).value N n z) = c := by
      funext j
      induction j using Fin.addCases with
      | left j => simp only [c, Fin.append_left]
      | right j => simp only [c, Fin.append_right]
    have hcP : c ∘ Fin.castAdd s = fun j => (a j).value N n z := by
      funext j
      simp only [Function.comp_apply, c, Fin.append_left]
    have hcQ : c ∘ Fin.natAdd r = fun j => (b j).value N n z := by
      funext j
      simp only [Function.comp_apply, c, Fin.append_right]
    rw [hc]
    have hLP (j : ℕ) (hj : j ≤ K) : R.ψ (0 + j) =
        segmentKernel (Fin.castAdd s) 0 (le_refl _) (le_refl _) (P.ψ j) := by
      have hj' : j < K + 1 := by omega
      simpa only [Nat.zero_add, R, joinTapes, dif_pos hj']
    have hL := segment_rows P R (Fin.castAdd s) 0 c z hLP (fun j hj => by
      have hj' : j < K + 1 := by omega
      simp only [Nat.zero_add, R, joinTapes_input, Program.matIndex, joinTapes, if_pos hj',
        dif_pos hj', eq_self, true_and])
    have hRQ (j : ℕ) (hj : j ≤ L) : R.ψ (K + 1 + j) =
        segmentKernel (Fin.natAdd r) (K + 1) (le_refl _) (le_refl _) (Q.ψ j) := by
      have hj' : ¬ K + 1 + j < K + 1 := by omega
      simp only [R, joinTapes, dif_neg hj', Nat.add_sub_cancel_left]
    have hR := segment_rows Q R (Fin.natAdd r) (K + 1) c z hRQ (fun j _ => by
      have hj' : ¬ K + 1 + j < K + 1 := by omega
      simp only [R, joinTapes_input, Program.matIndex, joinTapes, if_neg hj', dif_neg hj',
        Nat.add_sub_cancel_left, eq_self, true_and])
    have eL (j : ℕ) (hj : j ≤ K) : R.momentAt H c z (0 + j) = P.momentAt K (c ∘ Fin.castAdd s) z j :=
      (moments_prefix R c z (b := 0 + K) (by dsimp [H]; omega) (j := 0 + j)
        (Nat.add_le_add_left hj 0)).trans (segment_moments P R _ 0 c z hLP hL hj)
    have eR (j : ℕ) (hj : j ≤ L) := segment_moments Q R _ (K + 1) c z hRQ hR hj
    have vL (j : Fin K) : R.rows H c z i (segmentIndex 0 (by dsimp [H]; omega) j) =
        P.rows K (c ∘ Fin.castAdd s) z i j :=
      (rows_prefix R c z (b := 0 + K) (by dsimp [H]; omega) i
        (segmentIndex 0 (le_refl _) j)).trans (hL i j)
    rw [ev n hn z i, ew n hn z i, ← hcP, ← hcQ]
    simp only [f', g', segmentKernel, rowIndex, scalarIndex_append, Function.comp_id]
    congr 1
    · congr 1
      · exact congrArg (Fin.append (c ∘ Fin.castAdd s)) (funext fun j => eL j (Nat.le_of_lt_succ j.isLt)).symm
      · exact congrArg (Fin.append (z.1 i)) (funext vL).symm
    · congr 1
      · exact congrArg (Fin.append (c ∘ Fin.natAdd r)) (funext fun j => eR j (Nat.le_of_lt_succ j.isLt)).symm
      · exact congrArg (Fin.append (z.1 i)) (funext (hR i)).symm

/-- Concatenate two finite programs with shared matrices and take a product Moment [TP4:1424–1440]. -/
theorem encode_row_gram (v w : Rows k d) (hv : EncodedRows N v) (hw : EncodedRows N w) :
    Represented N (fun _ z => Programs.Training.gram (v _ z) (w _ z)) := by
  obtain ⟨m, K, a, P, f, hP, hψ, hf, he⟩ :=
    encoded_zip N v w hv hw (· * ·) (fun _ _ _ hf hg => hf.mul hg)
  refine ⟨m, K, a, P, .test f, hP, hψ, hf, ?_⟩
  intro n hn z
  unfold Training.gram Program.eval
  congr 1
  exact Finset.sum_congr rfl (fun i _ => he n hn z i)

structure ForwardEncoding (N : Network k d) (u : Routine d) (t : ℕ) : Prop where
  feature : ∀ (l : Layer k) (ξ : Input d), EncodedRows N (fun _ z i => (state N u t z).x N.act ξ l i)
  changeRow : ∀ (kind : Feature) (l : Layer k) (ξ : Input d), EncodedRows N (fun n z i =>
    change N kind u t l ξ z i / widthScale n (prefixRate N.param l))
  readout : EncodedRows N (fun n z i => ((state N u t z).readout i - (initWeights N.param z).readout i) /
    widthScale n (N.param.stepCost (Fin.last _)))

def BackEncoding (N : Network k d) (u : Routine d) (t : ℕ) : Prop :=
  ∀ (l : Layer k) (ξ : Input d), EncodedRows N (fun n z i => (state N u t z).back N.act ξ l i /
    widthScale n (min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _))))

/-- Row encodings are extensional on the positive widths used by the evaluator. -/
private theorem encoded_congr {v w : Rows k d} (hv : EncodedRows N v)
    (he : ∀ n, 0 < n → ∀ z i, v n z i = w n z i) : EncodedRows N w := by
  obtain ⟨r, K, a, P, f, hφ, hψ, hf, h⟩ := hv
  exact ⟨r, K, a, P, f, hφ, hψ, hf, fun n hn z i => (he n hn z i).symm.trans (h n hn z i)⟩

/-- A row map can be composed into the terminal test. -/
private theorem encoded_map {v : Rows k d} (hv : EncodedRows N v) (f : ℝ → ℝ)
    (hf : ∃ C p, Limits.PseudoLipschitz (fun a : Fin 1 → ℝ => f (a 0)) C p) :
    EncodedRows N (fun n z i => f (v n z i)) := by
  obtain ⟨r, K, a, P, g, hφ, hψ, ⟨C', p', hg⟩, he⟩ := hv
  obtain ⟨C, p, hf⟩ := hf
  refine ⟨r, K, a, P, fun c u => f (g c u), hφ, hψ, ?_, ?_⟩
  · exact (LocPL.comp_pl hf (Θ := ℝ) (θ₀ := 0) (F := fun _ _ x => stacked g x)
      (fun _ => LocPL.of_pl hg)).pl_at
  · exact fun n hn z i => congrArg f (he n hn z i)

/-- A tape of length zero reads only its initial data. -/
private theorem encoded_base {r : ℕ} (a : Fin r → Register d)
    (f : (Fin r → ℝ) → (Fin (d + 1) → ℝ) → ℝ) (hf : Joint f) :
    EncodedRows N (fun n z i => f (fun j => (a j).value N n z) (z.1 i)) := by
  let P : Program k (d + 1) r :=
    ⟨fun _ => none, fun _ => false, fun _ => 1, fun _ _ _ => 0, fun _ _ _ => 0⟩
  let g : Test r (d + 1) 0 := fun c u => f (c ∘ Fin.castAdd 1) (u ∘ Fin.castAdd 0)
  refine ⟨r, 0, a, P, g, ?_, ?_, joint_reindex hf _ _, ?_⟩
  · intro j
    exact (GenX.plx_const 0).pl
  · intro j
    exact Or.inl (GenX.plx_const 0).pl
  · intro n hn z i
    simp only [g, Function.comp_def, Fin.append_left]

/-- A new instruction can read the finished tape, including its terminal moment. -/
private def appendStep {M D r : ℕ} (P : Program M D r) (K : ℕ) (w : Option (Fin M))
    (f g : Kernel r D (K + 1)) : Program M D r where
  mat j := if j ≤ K then P.mat j else if j = K + 1 then w else none
  tr j := if j ≤ K then P.tr j else false
  σ j := if j ≤ K then P.σ j else 1
  φ j := if j ≤ K then P.φ j else if h : j = K + 1 then h.symm ▸ f else fun _ _ => 0
  ψ j := if j ≤ K then P.ψ j else if h : j = K + 1 then h.symm ▸ g else fun _ _ => 0

/-- A zero shift with the original registers acts as the identity. -/
private theorem segmentKernel_id {r D b : ℕ} (f : Kernel r D b) :
    segmentKernel id 0 (Nat.zero_add b).le (Nat.zero_add b).le f = f := by
  have index (a : ℕ) : scalarIndex (id : Fin a → Fin a) 0 (Nat.zero_add b).le = id := by
    funext i
    induction i using Fin.addCases with
    | left j =>
      simp only [scalarIndex, Fin.append_left, id_eq]
    | right j =>
      simp only [scalarIndex, Fin.append_right, id_eq]
      exact congrArg (Fin.natAdd a) (Fin.ext (Nat.zero_add j.val))
  simp only [segmentKernel, rowIndex, index, Function.comp_id]

/-- The instruction appended to a regular tape preserves regularity. -/
private theorem appendStep_regular {M D r : ℕ} (P : Program M D r) {K : ℕ} (w : Option (Fin M))
    {f g : Kernel r D (K + 1)} (hP : ∀ j, Joint (P.input j))
    (hψ : ∀ j, Joint (P.ψ j) ∨ ParameterOnly (P.ψ j)) (hf : Joint f)
    (hg : Joint g ∨ ParameterOnly g) :
    (∀ j, Joint ((appendStep P K w f g).input j)) ∧
    (∀ j, Joint ((appendStep P K w f g).ψ j) ∨ ParameterOnly ((appendStep P K w f g).ψ j)) := by
  constructor
  · intro j
    by_cases hj : j ≤ K
    · simpa only [Program.input, appendStep, if_pos hj] using hP j
    · by_cases he : j = K + 1
      · subst j
        cases w with
        | none => simpa [Program.input, appendStep, hj] using (GenX.plx_const 0).pl
        | some w => simpa [Program.input, appendStep, hj] using hf
      · simpa [Program.input, appendStep, hj, he] using (GenX.plx_const 0).pl
  · intro j
    by_cases hj : j ≤ K
    · simpa only [appendStep, if_pos hj] using hψ j
    · by_cases he : j = K + 1
      · subst j
        simpa only [appendStep, if_neg hj, dif_pos rfl] using hg
      · rw [show (appendStep P K w f g).ψ j = fun _ _ => 0 by
          simp only [appendStep, if_neg hj, dif_neg he]]
        exact Or.inl (GenX.plx_const 0).pl

/-- Appending an instruction leaves the decoded terminal test available at its input. -/
private theorem appendStep_args {M D r K n : ℕ} (P : Program M D r) (w : Option (Fin M))
    (f g : Kernel r D (K + 1)) (test : Test r D K) (c : Fin r → ℝ)
    (z : Programs.NoRank.Initial.Draw M D n) (i : Fin n) :
    let Q := appendStep P K w f g
    segmentKernel id 0 (Nat.zero_add (K + 1)).le (by omega) test
      (Fin.append c (fun j : Fin (K + 1) => Q.momentAt (K + 1) c z j.val))
      (Fin.append (z.1 i) (Q.rows (K + 1) c z i)) =
    test (Fin.append c (fun j : Fin (K + 1) => P.momentAt K c z j.val))
      (Fin.append (z.1 i) (P.rows K c z i)) := by
  let Q := appendStep P K w f g
  change _ = _
  have hψ (j : ℕ) (hj : j ≤ K) : Q.ψ (0 + j) =
      segmentKernel id 0 (le_refl _) (le_refl _) (P.ψ j) := by
    simpa only [Q, Nat.zero_add, appendStep, if_pos hj, segmentKernel_id]
  have hh := segment_rows P Q id 0 c z hψ (fun j hj => by
    simp only [Q, Nat.zero_add, appendStep, Program.matIndex, Program.input,
      if_pos (Nat.le_of_lt hj), segmentKernel_id, eq_self, true_and])
  have hm (j : Fin (K + 1)) : Q.momentAt (K + 1) c z (0 + j.val) = P.momentAt K c z j.val :=
    (moments_prefix Q c z (b := 0 + K) (by omega) (j := 0 + j.val)
      (by have := j.isLt; omega)).trans
      (segment_moments P Q id 0 c z hψ hh (Nat.le_of_lt_succ j.isLt))
  have hr (j : Fin K) : Q.rows (K + 1) c z i (segmentIndex 0 (by omega) j) =
      P.rows K c z i j :=
    (rows_prefix Q c z (b := 0 + K) (by omega) i (segmentIndex 0 (le_refl _) j)).trans (hh i j)
  simp only [segmentKernel, rowIndex, scalarIndex_append, Function.comp_id]
  congr 1
  · apply congrArg (Fin.append c)
    funext j
    exact hm j
  · exact congrArg (Fin.append (z.1 i)) (funext hr)

/-- Multiply an encoded row by the normalized initial matrix at its original index. -/
private theorem encoded_matrix {v : Rows k d} (hv : EncodedRows N v) (w : Fin k) :
    EncodedRows N (fun n z i => Ops.linear (1 / Real.sqrt n) (blk z.2 w) (v n z) i) := by
  obtain ⟨r, K, a, P, f, hP, hψ, hf, he⟩ := hv
  let f' : Kernel r (d + 1) (K + 1) :=
    segmentKernel id 0 (Nat.zero_add (K + 1)).le (by omega) f
  let f₀ : Kernel r (d + 1) (K + 1) := fun _ _ => 0
  let Q := appendStep P K (some w) f' f₀
  have hf' : Joint f' := joint_reindex hf _ _
  have hf₀ : Joint f₀ := (GenX.plx_const 0).pl
  have hreg := appendStep_regular P (some w) hP hψ hf' (Or.inl hf₀)
  let g : Test r (d + 1) (K + 2) := fun _ x => x (Fin.natAdd (d + 1) (Fin.last (K + 1)))
  refine ⟨r, K + 2, a, Q, g, hreg.1, hreg.2, ?_, ?_⟩
  · exact (GenX.plx_coord _).pl
  · intro n hn z i
    let c := fun j => (a j).value N n z
    change Ops.linear (1 / Real.sqrt n) (blk z.2 w) (v n z) i =
      Q.rows (K + 2) c z i (Fin.last (K + 1))
    have hlt : ¬ K + 1 ≤ K := by omega
    have hmat : blk (zeroExtend z.2) (Q.matIndex (K + 1)) = blk z.2 w := by
      funext i j
      simp only [Q, Program.matIndex, appendStep, if_neg hlt, if_pos rfl, blk, zeroExtend, Fin.snoc_castSucc]
    have hx : IV.inpV Q.σ (fixed Q.input c) (fixed Q.ψ c) z.1
        (Q.rows (K + 1) c z) = v n z := by
      funext i
      rw [IV.inpV]
      change Q.σ (K + 1) * Q.input (K + 1) _ _ = _
      simp only [Q, Program.input, appendStep, if_neg hlt, if_pos rfl, dif_pos rfl, one_mul]
      exact (appendStep_args P (some w) f' f₀ f c z i).trans (he n hn z i).symm
    have ht : Q.tr (K + 1) = false := by simp only [Q, appendStep, if_neg hlt]
    rw [show Q.rows (K + 2) c z i (Fin.last (K + 1)) =
      Ops.linear (1 / Real.sqrt n) (blk (zeroExtend z.2) (Q.matIndex (K + 1)))
        (IV.inpV Q.σ (fixed Q.input c) (fixed Q.ψ c) z.1 (Q.rows (K + 1) c z)) i by
      simp [IV.gvarsV, ht], hmat, hx]

/-- The first preactivation uses the fixed input fan-in. -/
private theorem weights_h_zero {n : ℕ} (w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) :
    w.h φ ξ 0 = Training.hid w.input ξ := by
  simp only [Weights.h, Fin.induction_zero]

/-- An internal forward instruction acts on the preceding activated row. -/
private theorem weights_h_succ {n : ℕ} (w : Weights k d n) (φ : ℝ → ℝ)
    (ξ : Input d) (l : Fin k) :
    w.h φ ξ l.succ = Ops.linear 1 (w.hidden l) (w.x φ ξ l.castSucc) := by
  simp only [Weights.h, Fin.induction_succ, Weights.x]

/-- Compile the untrained preactivations from the input columns and fresh matrices. -/
private theorem encoded_initial_pre (hφ : Smooth N.act) (hp : N.param.InitStable)
    (l : Layer k) (ξ : Input d) :
    EncodedRows N (fun _ z i => (initWeights N.param z).h N.act ξ l i) := by
  have hact := hφ.2 N.act (by simp)
  have hfirst : N.param.initCost 0 = 0 := by
    simpa [AbcParam.firstIndicator] using hp.1 (0 : Layer k)
  have hhidden (j : Fin k) : N.param.initCost j.succ.castSucc = 1 / 2 := by
    simpa [AbcParam.firstIndicator] using hp.1 j.succ
  have hpowers (n : ℕ) (j : Fin k) : widthScale n (N.param.initCost j.succ.castSucc) =
      1 / Real.sqrt n := by
    rw [hhidden j, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow, one_div]
  induction l using Fin.induction with
  | zero =>
    let f : (Fin 0 → ℝ) → (Fin (d + 1) → ℝ) → ℝ :=
      fun _ x => (∑ j : Fin d, x j.castSucc * ξ j) * (1 / Real.sqrt d)
    have hf : Joint f := by
      have hs := GenX.plx_sum
        (fun j (x : Fin (0 + (d + 1)) → ℝ) => x (Fin.natAdd 0 j.castSucc) * ξ j)
        (fun j : Fin d => (GenX.plx_coord _).mul (GenX.plx_const (ξ j)))
      exact (hs.mul (GenX.plx_const (1 / Real.sqrt d))).pl
    apply encoded_congr N (encoded_base N Fin.elim0 f hf)
    intro n hn z i
    simp [f, Weights.h, Training.hid, initWeights, hfirst, widthScale, Training.Ue, Ops.linear_apply]
  | succ j ih =>
    have he := encoded_matrix N (encoded_map N ih N.act hact) j
    apply encoded_congr N he
    intro n hn z i
    let x := (initWeights N.param z).x N.act ξ j.castSucc
    change Ops.linear (1 / Real.sqrt n) (blk z.2 j) x i = (initWeights N.param z).h N.act ξ j.succ i
    rw [weights_h_succ]
    change Ops.linear (1 / Real.sqrt n) (blk z.2 j) x i =
      Ops.linear 1 ((initWeights N.param z).hidden j) x i
    simp only [initWeights, hpowers n j, Ops.linear_apply, mul_one, Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro a _
    ring

/-- The input rows and fresh forward matrices start the time induction [MP:305–309]. -/
theorem encode_initial_forward (hφ : Smooth N.act) (hp : N.param.InitStable) (u : Routine d) :
    ForwardEncoding N u 0 := by
  have hz : EncodedRows N (fun _ _ _ => 0) :=
    encoded_base N (Fin.elim0 : Fin 0 → Register d) (fun _ _ => 0) (GenX.plx_const 0).pl
  refine ⟨?_, ?_, ?_⟩
  · intro l ξ
    exact encoded_map N (encoded_initial_pre N hφ hp l ξ) N.act (hφ.2 N.act (by simp))
  · intro kind l ξ
    apply encoded_congr N hz
    intro n hn z i
    simp [change, state, trajectory]
  · apply encoded_congr N hz
    intro n hn z i
    simp [state, trajectory]

/-- A regular row average can feed an arbitrary continuous scalar-only instruction. -/
private theorem encoded_feedback {v : Rows k d} (hv : EncodedRows N v) (F : ℝ → ℝ)
    (hF : Continuous F) :
    EncodedRows N (fun n z _ => F ((∑ i, v n z i) / n)) := by
  obtain ⟨r, K, a, P, f, hP, hψ, hf, he⟩ := hv
  let f' : Kernel r (d + 1) (K + 1) :=
    segmentKernel id 0 (Nat.zero_add (K + 1)).le (by omega) f
  let Q := appendStep P K none (fun _ _ => 0) f'
  have hf' : Joint f' := joint_reindex hf _ _
  have hQ := appendStep_regular P none hP hψ (GenX.plx_const 0).pl
    (Or.inl hf')
  let h : Test r (d + 1) (K + 1) := fun c _ => c (Fin.natAdd r (Fin.last (K + 1)))
  let g : Kernel r (d + 1) (K + 2) := fun c u =>
    F (segmentKernel id 0 (Nat.zero_add (K + 2)).le (by omega) h c u)
  let R := appendStep Q (K + 1) none (fun _ _ => 0) g
  have hg : ParameterOnly g := by
    refine ⟨fun c => F (c (scalarIndex id 0 (Nat.zero_add (K + 2)).le
      (Fin.natAdd r (Fin.last (K + 1))))), hF.comp (continuous_apply _), ?_⟩
    intro c u
    rfl
  have hR := appendStep_regular Q none hQ.1 hQ.2 (GenX.plx_const 0).pl (Or.inr hg)
  let o : Test r (d + 1) (K + 2) := fun c _ => c (Fin.natAdd r (Fin.last (K + 2)))
  refine ⟨r, K + 2, a, R, o, hR.1, hR.2, (GenX.plx_coord _).pl, ?_⟩
  intro n hn z i
  let c := fun j => (a j).value N n z
  have hnR : (n : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hn)
  have hq : Q.momentAt (K + 1) c z (K + 1) = (∑ i, v n z i) / n := by
    rw [IV.momV_eq (ψ := fixed Q.ψ c) z.1 (Q.rows (K + 1) c z) (K + 1), dif_pos le_rfl]
    have hj : ¬ K + 1 ≤ K := by omega
    apply congrArg (fun S : ℝ => S / n)
    apply Finset.sum_congr rfl
    intro v _
    have hψQ : Q.ψ (K + 1) = f' := by simp only [Q, appendStep, if_neg hj, dif_pos rfl]
    change Q.ψ (K + 1) _ _ = _
    rw [hψQ]
    exact (appendStep_args P none (fun _ _ => 0) f' f c z v).trans (he n hn z v).symm
  change _ = R.momentAt (K + 2) c z (K + 2)
  rw [IV.momV_eq (ψ := fixed R.ψ c) z.1 (R.rows (K + 2) c z) (K + 2), dif_pos le_rfl]
  have hj : ¬ K + 2 ≤ K + 1 := by omega
  have hs (v : Fin n) : fixed R.ψ c (K + 2)
      (fun j : Fin (K + 2) => R.momentAt (K + 2) c z j.val)
      (Fin.append (z.1 v) (R.rows (K + 2) c z v)) = F (Q.momentAt (K + 1) c z (K + 1)) := by
    have hψR : R.ψ (K + 2) = g := by simp only [R, appendStep, if_neg hj, dif_pos rfl]
    simp only [fixed, hψR, g]
    rw [appendStep_args Q none (fun _ _ => 0) g h c z v]
    simp only [h, Fin.append_right, Fin.val_last]
  simp only [Fin.castLE_refl, hs, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ hnR, hq]

/-- Constants require no scalar registers. -/
private theorem encoded_const (x : ℝ) : EncodedRows N (fun _ _ _ => x) :=
  encoded_base N (Fin.elim0 : Fin 0 → Register d) (fun _ _ => x) (GenX.plx_const x).pl

/-- Add encoded rows on the same draw. -/
private theorem encoded_add {v w : Rows k d} (hv : EncodedRows N v) (hw : EncodedRows N w) :
    EncodedRows N (fun n z i => v n z i + w n z i) :=
  encoded_zip N v w hv hw (· + ·) (fun _ _ _ hf hg => hf.add hg)

/-- Multiply encoded rows on the same draw. -/
private theorem encoded_mul {v w : Rows k d} (hv : EncodedRows N v) (hw : EncodedRows N w) :
    EncodedRows N (fun n z i => v n z i * w n z i) :=
  encoded_zip N v w hv hw (· * ·) (fun _ _ _ hf hg => hf.mul hg)

/-- Sum a finite history of encoded rows. -/
private theorem encoded_sum {T : ℕ} (v : ℕ → Rows k d)
    (hv : ∀ j < T, EncodedRows N (v j)) :
    EncodedRows N (fun n z i => ∑ j ∈ Finset.range T, v j n z i) := by
  induction T with
  | zero => simpa only [Finset.range_zero, Finset.sum_empty] using encoded_const N 0
  | succ T ih =>
    simpa only [Finset.sum_range_succ] using
      encoded_add N (ih fun j hj => hv j (Nat.lt_succ_of_lt hj)) (hv T (Nat.lt_succ_self T))

/-- Read one permitted scalar at every row. -/
private theorem encoded_register (a : Register d) :
    EncodedRows N (fun n z _ => a.value N n z) := by
  exact encoded_base N (fun _ : Fin 1 => a) (fun c _ => c 0) (GenX.plx_coord _).pl

/-- Read the standard Gaussian column used by the untrained output weights. -/
private theorem encoded_readout_column :
    EncodedRows N (fun _ z i => Training.ve z.1 i) :=
  encoded_base N (Fin.elim0 : Fin 0 → Register d) (fun _ x => x (Fin.last d)) (GenX.plx_coord _).pl

/-- A positive width has a nonzero scale at every real exponent. -/
private theorem widthScale_ne {n : ℕ} (hn : 0 < n) (e : ℝ) : widthScale n e ≠ 0 :=
  ne_of_gt (Real.rpow_pos_of_pos (Nat.cast_pos.mpr hn) _)

/-- Factor a chosen width power out of another width power. -/
private theorem widthScale_factor {n : ℕ} (hn : 0 < n) (a b : ℝ) :
    widthScale n a = widthScale n b * widthScale n (a - b) := by
  unfold widthScale
  rw [← Real.rpow_add (Nat.cast_pos.mpr hn), show -b + -(a - b) = -a by ring]

/-- Moving between a sum and a mean changes the exponent by one. -/
private theorem widthScale_mean {n : ℕ} (hn : 0 < n) (e S : ℝ) :
    widthScale n (e - 1) * (S / n) = widthScale n e * S := by
  have hone : widthScale n 1 = (n : ℝ)⁻¹ := Real.rpow_neg_one _
  rw [widthScale_factor hn e (e - 1), show e - (e - 1) = 1 by ring, hone, div_eq_mul_inv]
  ring

/-- A constant row averages to its value at positive width. -/
private theorem mean_const {n : ℕ} (hn : 0 < n) (x : ℝ) :
    (∑ _ : Fin n, x) / n = x := by
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_div_cancel_left₀ _ (ne_of_gt (Nat.cast_pos.mpr hn))]

/-- Average the derivative along a segment, including when its endpoints coincide. -/
private def derivativeMean (φ : ℝ → ℝ) (a b : ℝ) : ℝ :=
  ∫ t in (0 : ℝ)..1, deriv φ ((1 - t) * a + t * b)

/-- The derivative average gives the exact activation increment. -/
private theorem derivativeMean_change {φ : ℝ → ℝ} (hφ : Smooth φ) (a b : ℝ) :
    φ b - φ a = (b - a) * derivativeMean φ a b := by
  let y := fun t : ℝ => (1 - t) * a + t * b
  have hy (t : ℝ) : HasDerivAt y (b - a) t := by
    have ht := hasDerivAt_id t
    convert (((hasDerivAt_const t (1 : ℝ)).sub ht).mul_const a).add (ht.mul_const b) using 1 <;>
      simp [y, id] <;> ring
  have hd (t : ℝ) : HasDerivAt (fun t => φ (y t)) (deriv φ (y t) * (b - a)) t :=
    (hφ.1 (y t)).hasDerivAt.comp t (hy t)
  obtain ⟨C, p, hp⟩ := hφ.2 (deriv φ) (by simp)
  have hc : Continuous (deriv φ) := by
    simpa using hp.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
  have hyc : Continuous y :=
    ((continuous_const.sub continuous_id).mul continuous_const).add (continuous_id.mul continuous_const)
  have H := intervalIntegral.integral_deriv_eq_sub' (a := (0 : ℝ)) (b := 1) (fun t => φ (y t))
    (funext fun t => (hd t).deriv) (fun t _ => (hd t).differentiableAt)
    (((hc.comp hyc).mul continuous_const).continuousOn)
  calc
    φ b - φ a = ∫ t in (0 : ℝ)..1, deriv φ (y t) * (b - a) := by
      simpa [y] using H.symm
    _ = (b - a) * derivativeMean φ a b := by
      rw [intervalIntegral.integral_mul_const, derivativeMean]
      exact mul_comm _ _

/-- Averaging preserves the derivative's joint pseudo-Lipschitz bound on the endpoints. -/
private theorem derivativeMean_pl {φ : ℝ → ℝ} (hφ : Smooth φ) :
    GenX.Plx (fun x : Fin 2 → ℝ => derivativeMean φ (x 0) (x 1)) := by
  obtain ⟨C, p, hC⟩ := hφ.2 (deriv φ) (by simp)
  have hc : Continuous (deriv φ) := by
    simpa using hC.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
  have hC' := hC.abs_const
  refine LocPL.of_pl (L := |C|) (p := p) ?_
  intro x y
  let J (t : ℝ) (x : Fin 2 → ℝ) : Fin 1 → ℝ := fun _ => (1 - t) * x 0 + t * x 1
  have hnorm (t : ℝ) (ht0 : 0 ≤ t) (ht1 : t ≤ 1) (x : Fin 2 → ℝ) : ‖J t x‖ ≤ ‖x‖ := by
    apply (pi_norm_le_iff_of_nonneg (norm_nonneg x)).2
    intro i
    change ‖(1 - t) * x 0 + t * x 1‖ ≤ ‖x‖
    calc
      ‖(1 - t) * x 0 + t * x 1‖ ≤ ‖(1 - t) * x 0‖ + ‖t * x 1‖ := norm_add_le _ _
      _ = (1 - t) * ‖x 0‖ + t * ‖x 1‖ := by
        simp only [norm_mul, Real.norm_of_nonneg (sub_nonneg.mpr ht1), Real.norm_of_nonneg ht0]
      _ ≤ (1 - t) * ‖x‖ + t * ‖x‖ :=
        add_le_add (mul_le_mul_of_nonneg_left (norm_le_pi_norm x 0) (sub_nonneg.mpr ht1))
          (mul_le_mul_of_nonneg_left (norm_le_pi_norm x 1) ht0)
      _ = ‖x‖ := by ring
  have hsub (t : ℝ) : J t x - J t y = J t (x - y) := by
    funext i
    simp only [J, Pi.sub_apply]
    ring
  have hi (x : Fin 2 → ℝ) : IntervalIntegrable (fun t : ℝ => deriv φ (J t x 0)) volume 0 1 :=
    (hc.comp (((continuous_const.sub continuous_id).mul continuous_const).add
      (continuous_id.mul continuous_const))).intervalIntegrable _ _
  change |derivativeMean φ (x 0) (x 1) - derivativeMean φ (y 0) (y 1)| ≤ _
  simp only [derivativeMean]
  rw [← intervalIntegral.integral_sub (hi x) (hi y)]
  rw [← Real.norm_eq_abs]
  have hb := intervalIntegral.norm_integral_le_of_norm_le_const
    (a := (0 : ℝ)) (b := 1)
    (f := fun t => deriv φ (J t x 0) - deriv φ (J t y 0))
    (C := |C| * (1 + ‖x‖ + ‖y‖) ^ p * ‖x - y‖) (fun t ht => by
      rw [Set.uIoc_of_le zero_le_one] at ht
      have ht0 : 0 ≤ t := le_of_lt ht.1
      rw [Real.norm_eq_abs]
      calc
        _ ≤ |C| * (1 + ‖J t x‖ + ‖J t y‖) ^ p * ‖J t x - J t y‖ := hC' _ _
        _ ≤ _ := by
          rw [hsub]
          have hpw : (1 + ‖J t x‖ + ‖J t y‖) ^ p ≤ (1 + ‖x‖ + ‖y‖) ^ p :=
            pow_le_pow_left₀ (by positivity)
              (add_le_add (add_le_add_left (hnorm t ht0 ht.2 x) 1) (hnorm t ht0 ht.2 y)) _
          exact mul_le_mul (mul_le_mul_of_nonneg_left hpw (abs_nonneg C))
            (hnorm t ht0 ht.2 (x - y)) (norm_nonneg _) (by positivity))
  simpa [J] using hb

/-- Apply the derivative average to two encoded preactivation rows. -/
private theorem encoded_derivativeMean {v w : Rows k d} (hφ : Smooth N.act)
    (hv : EncodedRows N v) (hw : EncodedRows N w) :
    EncodedRows N (fun n z i => derivativeMean N.act (v n z i) (w n z i)) := by
  apply encoded_zip N v w hv hw (derivativeMean N.act)
  intro m f g hf hg
  obtain ⟨C, p, h⟩ := (derivativeMean_pl hφ).pl
  have hcoord (j : Fin 2) :
      GenX.Plx (fun x : Fin m → ℝ => if j = 0 then f x else g x) := by
    by_cases hj : j = 0
    · simpa only [if_pos hj] using hf
    · simpa only [if_neg hj] using hg
  simpa only [if_pos rfl, if_neg (show (1 : Fin 2) ≠ 0 by norm_num)] using
    (LocPL.comp_pl h (Θ := ℝ) (θ₀ := 0) (F := fun j _ x => if j = 0 then f x else g x) hcoord)

/-- Multiply width powers at positive width. -/
private theorem widthScale_add {n : ℕ} (hn : 0 < n) (a b : ℝ) :
    widthScale n (a + b) = widthScale n a * widthScale n b := by
  unfold widthScale
  rw [neg_add, Real.rpow_add (Nat.cast_pos.mpr hn)]

/-- Telescope a scaled increment while holding the evaluation input fixed. -/
private theorem normalized_motion {n : ℕ} (hn : 0 < n) (e : ℝ) (a b : ℕ → ℝ)
    (h : ∀ j, a (j + 1) = a j + widthScale n e * b j) (T : ℕ) (base : ℝ) :
    (a T - base) / widthScale n e =
      (a 0 - base) / widthScale n e + ∑ j ∈ Finset.range T, b j := by
  have he (j : ℕ) : a j = a 0 + widthScale n e * ∑ l ∈ Finset.range j, b l := by
    induction j with
    | zero => simp
    | succ j ih =>
      rw [h j, ih, Finset.sum_range_succ]
      ring
  rw [he T, show a 0 + widthScale n e * (∑ l ∈ Finset.range T, b l) - base =
      (a 0 - base) + widthScale n e * (∑ l ∈ Finset.range T, b l) by ring,
    add_div, mul_div_cancel_left₀ _ (widthScale_ne hn e)]

/-- Acting on a fixed input contracts a rank-one weight correction to one scalar. -/
private theorem linear_rank_sub {m n : ℕ} (c : ℝ) (W : Fin m → Fin n → ℝ)
    (a : Fin m → ℝ) (b x : Fin n → ℝ) (i : Fin m) :
    Ops.linear c (fun i j => W i j - a i * b j) x i =
      Ops.linear c W x i - (a i * (∑ j, b j * x j)) * c := by
  have hsum : (∑ j, (a i * b j) * x j) = a i * ∑ j, b j * x j := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun j _ => mul_assoc _ _ _)
  simp only [Ops.linear_apply, sub_mul, Finset.sum_sub_distrib, hsum]

/-- Expand all past outer products against the new forward inputs [MP:415–469, 493–509]. -/
theorem encode_next_forward (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ)
    (past : ∀ j, j ≤ t → ForwardEncoding N u j ∧ BackEncoding N u j) :
    ForwardEncoding N u (t + 1) := by
  let T := t + 1
  let p := N.param
  let s := p.initCost (Fin.last (k + 1))
  let q := p.stepCost (Fin.last (k + 1))
  let m := min s q
  let ρ := prefixRate p
  let e := p.layerR
  let w {n : ℕ} (z : Draw k d n) (j : ℕ) := state N u j z
  let X (j : ℕ) (l : Layer k) (ξ : Input d) : Rows k d :=
    fun _ z i => (w z j).x N.act ξ l i
  let H (l : Layer k) (ξ : Input d) : Rows k d :=
    fun _ z i => (initWeights p z).h N.act ξ l i
  let Y (kind : Feature) (j : ℕ) (l : Layer k) (ξ : Input d) : Rows k d :=
    fun n z i => change N kind u j l ξ z i / widthScale n (ρ l)
  let V (j : ℕ) : Rows k d :=
    fun n z i => ((w z j).readout i - (initWeights p z).readout i) / widthScale n q
  -- MP:357–361 uses preactivation adjoints in the weight updates (TP4 notes §9a-9).
  let B (j : ℕ) (l : Layer k) : Rows k d :=
    fun n z i => (w z j).back N.act (u.sample j) l i / widthScale n m
  let G (j : ℕ) : Rows k d :=
    fun _ z _ => deriv (u.loss j) ((w z j).f N.act (u.sample j))
  let v₀ : Rows k d := fun _ z i => Training.ve z.1 i
  have hr (l : Layer k) (a : Layer k) (ha : a ≤ l) : ρ l ≤ e a :=
    Finset.inf'_le _ (Finset.mem_filter.mpr ⟨Finset.mem_univ _, ha⟩)
  have hglobal (a : Layer k) : p.r ≤ e a := Finset.inf'_le _ (Finset.mem_univ _)
  have hρ (l : Layer k) : p.r ≤ ρ l :=
    (Finset.le_inf'_iff _).2 (fun a _ => hglobal a)
  have hρ₀ (l : Layer k) : 0 ≤ ρ l := le_trans hp.2.1 (hρ l)
  have hlast : ρ (Fin.last k) = p.r := by
    apply le_antisymm _ (hρ _)
    exact (Finset.le_inf'_iff _).2 (fun a _ => hr (Fin.last k) a (Fin.le_last a))
  have hρstep (l : Fin k) : ρ l.succ ≤ ρ l.castSucc :=
    (Finset.le_inf'_iff _).2 (fun a ha => hr l.succ a ((Finset.mem_filter.mp ha).2.trans
      (show l.castSucc ≤ l.succ from Nat.le_succ _)))
  have hefirst : e 0 = p.stepCost 0 + m := by
    simp only [e, AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator, Fin.val_zero, if_pos rfl]
    dsimp only [m, s, q]
    ring
  have heinner (l : Fin k) : e l.succ = p.stepCost l.succ.castSucc + m - 1 := by
    simp only [e, AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator, Fin.val_succ,
      Nat.add_one_ne_zero, if_false]
    dsimp only [m, s, q]
    ring
  have hq : 0 ≤ q - 1 := sub_nonneg.mpr hp.2.2.1
  have hs : 0 ≤ s + ρ (Fin.last k) - 1 := by
    rw [hlast]
    exact sub_nonneg.mpr hp.2.2.2
  have hprev (j : ℕ) (hj : j < T) : ForwardEncoding N u j ∧ BackEncoding N u j :=
    past j (Nat.le_of_lt_succ hj)
  have epow (a : ℝ) (ha : 0 ≤ a) :
      EncodedRows N (fun n _ _ => widthScale n a) :=
    encoded_register N (.scale a ha)
  have egram {v v' : Rows k d} (hv : EncodedRows N v) (hv' : EncodedRows N v') :
      EncodedRows N (fun n z _ => Training.gram (v n z) (v' n z)) :=
    encoded_feedback N (encoded_mul N hv hv') id continuous_id
  have eG (j : ℕ) (hj : j < T) : EncodedRows N (G j) := by
    let ξ := u.sample j
    let l := Fin.last k
    have h1 := encoded_mul N (epow (q - 1) hq)
      (egram (hprev j hj).1.readout ((hprev j hj).1.feature l ξ))
    have h2 := encoded_mul N (epow (s + ρ l - 1) hs)
      (egram (encoded_readout_column N) ((hprev j hj).1.changeRow .post l ξ))
    have elog : EncodedRows N (fun _ z _ => (w z j).f N.act ξ) := by
      apply encoded_congr N (encoded_add N (encoded_register N (.initial ξ)) (encoded_add N h1 h2))
      intro n hn z i
      change initialLogit N ξ n z +
        (widthScale n (q - 1) * Training.gram (V j n z) (X j l ξ n z) +
          widthScale n (s + ρ l - 1) * Training.gram (v₀ n z) (Y .post j l ξ n z)) = _
      have hA : widthScale n (q - 1) * Training.gram (V j n z) (X j l ξ n z) =
          readoutUpdate (initWeights p z) (w z j) N.act ξ := by
        unfold Training.gram readoutUpdate
        rw [widthScale_mean hn]
        simp only [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        dsimp only [V, X]
        field_simp [widthScale_ne hn q] <;> ring
      have hB : widthScale n (s + ρ l - 1) * Training.gram (v₀ n z) (Y .post j l ξ n z) =
          readoutOnFeatureChange (initWeights p z) (w z j) N.act ξ := by
        unfold Training.gram readoutOnFeatureChange
        rw [widthScale_mean hn, widthScale_add hn]
        simp only [Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro i _
        change widthScale n s * widthScale n (ρ l) *
            (Training.ve z.1 i * (((w z j).x N.act ξ l i - (initWeights p z).x N.act ξ l i) /
              widthScale n (ρ l))) =
          widthScale n s * Training.ve z.1 i *
            ((w z j).x N.act ξ l i - (initWeights p z).x N.act ξ l i)
        field_simp [widthScale_ne hn (ρ l)] <;> ring
      rw [hA, hB, ← logit_change (initWeights p z) (w z j)]
      change (initWeights p z).f N.act ξ + ((w z j).f N.act ξ - (initWeights p z).f N.act ξ) = _
      ring
    apply encoded_congr N (encoded_feedback N elog (deriv (u.loss j)) (u.continuousGrad j))
    intro n hn z i
    rw [mean_const hn]
  have hback {n : ℕ} (hn : 0 < n) (z : Draw k d n) (j : ℕ) (l : Layer k) (i : Fin n) :
      (w z j).back N.act (u.sample j) l i = widthScale n m * B j l n z i := by
    dsimp only [B]
    field_simp [widthScale_ne hn m] <;> ring
  have finish (l : Layer k) (ξ : Input d) (he : EncodedRows N (Y .pre T l ξ)) :
      EncodedRows N (X T l ξ) ∧ EncodedRows N (Y .pre T l ξ) ∧
        EncodedRows N (Y .post T l ξ) := by
    have h0 := encoded_initial_pre N hφ hp.1 l ξ
    have hnow : EncodedRows N (fun _ z i => (w z T).h N.act ξ l i) := by
      apply encoded_congr N (encoded_add N h0 (encoded_mul N (epow (ρ l) (hρ₀ l)) he))
      intro n hn z i
      change H l ξ n z i + widthScale n (ρ l) *
        (((w z T).h N.act ξ l i - H l ξ n z i) / widthScale n (ρ l)) = _
      field_simp [widthScale_ne hn (ρ l)] <;> ring
    refine ⟨encoded_map N hnow N.act (hφ.2 N.act (by simp)), he, ?_⟩
    apply encoded_congr N (encoded_mul N he (encoded_derivativeMean N hφ h0 hnow))
    intro n hn z i
    change (((w z T).h N.act ξ l i - H l ξ n z i) / widthScale n (ρ l)) *
      derivativeMean N.act (H l ξ n z i) ((w z T).h N.act ξ l i) =
        (N.act ((w z T).h N.act ξ l i) - N.act (H l ξ n z i)) / widthScale n (ρ l)
    rw [derivativeMean_change hφ (H l ξ n z i) ((w z T).h N.act ξ l i)]
    field_simp [widthScale_ne hn (ρ l)] <;> ring
  have body (l : Layer k) (ξ : Input d) :
      EncodedRows N (X T l ξ) ∧ EncodedRows N (Y .pre T l ξ) ∧
        EncodedRows N (Y .post T l ξ) := by
    induction l using Fin.induction with
    | zero =>
      let C (j : ℕ) := (∑ a, u.sample j a * ξ a) * ((1 / Real.sqrt d) * (1 / Real.sqrt d))
      let D (j : ℕ) : Rows k d := fun n z i =>
        widthScale n (e 0 - ρ 0) * (-u.η * C j) * G j n z i * B j 0 n z i
      apply finish 0 ξ
      have hD (j : ℕ) (hj : j < T) : EncodedRows N (D j) :=
        encoded_mul N (encoded_mul N (encoded_mul N (epow _ (sub_nonneg.mpr (hr 0 0 le_rfl)))
          (encoded_const N (-u.η * C j))) (eG j hj)) ((hprev j hj).2 0 (u.sample j))
      apply encoded_congr N (encoded_sum N D hD)
      intro n hn z i
      let f (j : ℕ) := (w z j).h N.act ξ 0 i
      have hf (j : ℕ) : f (j + 1) = f j + widthScale n (ρ 0) * D j n z i := by
        let a (i : Fin n) :=
          u.η * widthScale n (p.stepCost 0) * G j n z i *
            (w z j).back N.act (u.sample j) 0 i * (1 / Real.sqrt d)
        have hin : (w z (j + 1)).input = fun i l => (w z j).input i l - a i * u.sample j l := by
          funext i l
          change (w z j).input i l -
              u.η * widthScale n (p.stepCost 0) * G j n z i *
                (w z j).back N.act (u.sample j) 0 i * u.sample j l * (1 / Real.sqrt d) = _
          dsimp only [a]
          ring
        change (w z (j + 1)).h N.act ξ 0 i = (w z j).h N.act ξ 0 i + _
        simp only [weights_h_zero]
        rw [hin, Training.hid, linear_rank_sub]
        change Training.hid (w z j).input ξ i - (a i * (∑ l, u.sample j l * ξ l)) * (1 / Real.sqrt d) =
          Training.hid (w z j).input ξ i + widthScale n (ρ 0) *
            (widthScale n (e 0 - ρ 0) * (-u.η * C j) * G j n z i * B j 0 n z i)
        rw [← mul_assoc (widthScale n (ρ 0)), ← mul_assoc (widthScale n (ρ 0)),
          ← mul_assoc (widthScale n (ρ 0)), ← widthScale_factor hn (e 0) (ρ 0),
          hefirst, widthScale_add hn]
        dsimp only [a, C]
        rw [hback hn]
        ring
      change _ = (f T - f 0) / widthScale n (ρ 0)
      rw [normalized_motion hn _ f (fun j => D j n z i) hf, sub_self, zero_div, zero_add]
    | succ l ih =>
      let D (j : ℕ) : Rows k d := fun n z i =>
        widthScale n (e l.succ - ρ l.succ) * -u.η * G j n z i * B j l.succ n z i *
          Training.gram (X j l.castSucc (u.sample j) n z) (X T l.castSucc ξ n z)
      let A : Rows k d := fun n z i =>
        widthScale n (ρ l.castSucc - ρ l.succ) *
          Ops.linear (1 / Real.sqrt n) (blk z.2 l) (Y .post T l.castSucc ξ n z) i
      have hD (j : ℕ) (hj : j < T) : EncodedRows N (D j) :=
        encoded_mul N (encoded_mul N (encoded_mul N (encoded_mul N
          (epow _ (sub_nonneg.mpr (hr l.succ l.succ le_rfl))) (encoded_const N (-u.η)))
          (eG j hj)) ((hprev j hj).2 l.succ (u.sample j)))
          (egram ((hprev j hj).1.feature l.castSucc (u.sample j)) ih.1)
      have hA : EncodedRows N A := encoded_mul N
        (epow _ (sub_nonneg.mpr (hρstep l))) (encoded_matrix N ih.2.2 l)
      apply finish l.succ ξ
      apply encoded_congr N (encoded_add N hA (encoded_sum N D hD))
      intro n hn z i
      let x := X T l.castSucc ξ n z
      let f (j : ℕ) := Ops.linear 1 ((w z j).hidden l) x i
      have hf (j : ℕ) : f (j + 1) = f j + widthScale n (ρ l.succ) * D j n z i := by
        let a (i : Fin n) := u.η * widthScale n (p.stepCost l.succ.castSucc) * G j n z i *
          (w z j).back N.act (u.sample j) l.succ i
        have hlin := linear_rank_sub 1 ((w z j).hidden l) a
          (X j l.castSucc (u.sample j) n z) x i
        change Ops.linear 1 (fun i v => (w z j).hidden l i v - a i * X j l.castSucc (u.sample j) n z v) x i =
          f j + _
        rw [hlin, mul_one]
        let S := ∑ v, X j l.castSucc (u.sample j) n z v * x v
        have hscale :
            widthScale n (p.stepCost l.succ.castSucc) * widthScale n m * S =
              widthScale n (ρ l.succ) * widthScale n (e l.succ - ρ l.succ) * (S / n) := by
          rw [← widthScale_add hn, ← widthScale_factor hn (e l.succ) (ρ l.succ),
            heinner, widthScale_mean hn]
        change f j - a i * S = f j + widthScale n (ρ l.succ) *
          (widthScale n (e l.succ - ρ l.succ) * -u.η * G j n z i * B j l.succ n z i * (S / n))
        dsimp only [a]
        rw [hback hn]
        calc
          _ = f j - u.η * G j n z i * B j l.succ n z i *
              (widthScale n (p.stepCost l.succ.castSucc) * widthScale n m * S) := by ring
          _ = _ := by rw [hscale]; ring
      have hx (v : Fin n) : x v - (initWeights p z).x N.act ξ l.castSucc v =
          widthScale n (ρ l.castSucc) * Y .post T l.castSucc ξ n z v := by
        change x v - (initWeights p z).x N.act ξ l.castSucc v = widthScale n (ρ l.castSucc) *
          ((x v - (initWeights p z).x N.act ξ l.castSucc v) / widthScale n (ρ l.castSucc))
        field_simp [widthScale_ne hn (ρ l.castSucc)] <;> ring
      have hinit : widthScale n (p.initCost l.succ.castSucc) = 1 / Real.sqrt n := by
        have h := hp.1.1 l.succ
        simp only [AbcParam.firstIndicator, Fin.val_succ, Nat.add_one_ne_zero, if_false, sub_zero] at h
        rw [h, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow, one_div]
      have ha : (f 0 - H l.succ ξ n z i) / widthScale n (ρ l.succ) = A n z i := by
        suffices f 0 - H l.succ ξ n z i =
            widthScale n (ρ l.castSucc) *
              Ops.linear (1 / Real.sqrt n) (blk z.2 l) (Y .post T l.castSucc ξ n z) i by
          rw [this, widthScale_factor hn (ρ l.castSucc) (ρ l.succ)]
          dsimp only [A]
          field_simp [widthScale_ne hn (ρ l.succ)] <;> ring
        change Ops.linear 1 ((initWeights p z).hidden l) x i -
            (initWeights p z).h N.act ξ l.succ i = _
        rw [weights_h_succ]
        simp only [Ops.linear_apply, mul_one, ← Finset.sum_sub_distrib, ← mul_sub, initWeights, hinit]
        rw [Finset.sum_mul, Finset.mul_sum]
        apply Finset.sum_congr rfl
        intro v _
        rw [hx v]
        ring
      change _ = ((w z T).h N.act ξ l.succ i - H l.succ ξ n z i) / widthScale n (ρ l.succ)
      rw [weights_h_succ]
      change _ = (f T - H l.succ ξ n z i) / widthScale n (ρ l.succ)
      rw [normalized_motion hn _ f (fun j => D j n z i) hf, ha]
  refine ⟨fun l ξ => (body l ξ).1, ?_, ?_⟩
  · intro kind l ξ
    cases kind with
    | pre => exact (body l ξ).2.1
    | post => exact (body l ξ).2.2
  · let D (j : ℕ) : Rows k d := fun n z i => -u.η * G j n z i * X j (Fin.last k) (u.sample j) n z i
    have hD (j : ℕ) (hj : j < T) : EncodedRows N (D j) :=
      encoded_mul N (encoded_mul N (encoded_const N (-u.η)) (eG j hj))
        ((hprev j hj).1.feature (Fin.last k) (u.sample j))
    apply encoded_congr N (encoded_sum N D hD)
    intro n hn z i
    let f (j : ℕ) := (w z j).readout i
    have hf (j : ℕ) : f (j + 1) = f j + widthScale n q * D j n z i := by
      change f j - u.η * widthScale n q * G j n z i *
        X j (Fin.last k) (u.sample j) n z i = _
      dsimp only [D]
      ring
    change _ = (f T - f 0) / widthScale n q
    rw [normalized_motion hn _ f (fun j => D j n z i) hf, sub_self, zero_div, zero_add]

/-- Transposed propagation uses the current forward rows and only earlier SGD updates [MP:469–495]. -/
theorem encode_backward (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ)
    (now : ForwardEncoding N u t) (past : ∀ j, j < t → ForwardEncoding N u j ∧ BackEncoding N u j) :
    BackEncoding N u t := by
  sorry

theorem encode_stage (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ) :
    ForwardEncoding N u t ∧ BackEncoding N u t := by
  induction t using Nat.strong_induction_on with
  | _ t past =>
    have now : ForwardEncoding N u t := by
      cases t with
      | zero => exact encode_initial_forward N hφ hp.1 u
      | succ t => exact encode_next_forward N hφ hp u t (fun j hj => past j (Nat.lt_succ_of_le hj))
    exact ⟨now, encode_backward N hφ hp u t now past⟩

/-- thm:initstable [MP:251–282], retaining the expectation in eq:initstable. -/
theorem initial_iff [NeZero d] (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0) :
    InitialStable N ↔ N.param.InitStable := by
  sorry

/-- The untrained logit is a vanishing initial scalar on the open readout face [MP:382–384]. -/
theorem initial_zero (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) : AtLimit (initialLogit N ξ) 0 := by
  sorry

/-- Apply master_initial_ae to the actual Gaussian draw [TP4:1536–1549, MP:510–517]. -/
theorem represented_limit (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (s : Statistic k d) (he : Represented N s) :
    ∃ a, AtLimit s a := by
  sorry

/-- Squared normalized lifetime (pre)feature displacement, eq:Zzt [MP:415–509, 612–618]. -/
theorem encode_hidden_change (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d)
    (t : ℕ) (kind : Feature) (l : Layer k) (ξ : Input d) :
    Represented N (normalized (fun _ z => (Soundness.rms (change N kind u t l ξ z)) ^ 2)
      (2 * prefixRate N.param l)) := by
  sorry

/-- The two empirical readouts in eq:delflimit after their separate width scalings [MP:498–509, 593–604]. -/
theorem encode_readout_terms (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d)
    (t : ℕ) (ξ : Input d) :
    Represented N (normalized (fun _ z =>
      readoutUpdate (initWeights N.param z) (state N u t z) N.act ξ) (N.param.stepCost (Fin.last _) - 1)) ∧
    Represented N (normalized (fun _ z =>
      readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ)
      (N.param.initCost (Fin.last _) + N.param.r - 1)) := by
  sorry

theorem executed_bounds (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hs : 1/2 < N.param.initCost (Fin.last _))
    (u : Routine d) (t : ℕ) (ξ : Input d) :
    (∀ kind l, StarUpper N (fun _ z => Soundness.rms (change N kind u t l ξ z))) ∧
      StarUpper N (logits N u t ξ) := by
  sorry

/-- TP4 Thm 3.3 sufficiency on independent widths, prop:pseudostable=>stable [MP:606–611]. -/
theorem stable_of_conditions [NeZero d] (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) : Stable N :=
  ⟨(initial_iff N hφ hne).2 hp.1, executed_bounds N hφ hp hs⟩

/-- The strict output facets kill both lifetime logit terms [MP:598–604]. -/
theorem trivial_of_strict_facets (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1/2 < N.param.initCost (Fin.last _)) (ho : ¬ N.param.ReadoutTight) : Trivial N := by
  sorry

/-- A positive prefix rate freezes each (pre)feature and its Gram [MP:612–618, eq:Zzt]. -/
theorem fixes_of_prefix_pos (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1/2 < N.param.initCost (Fin.last _)) (l : Layer k) (hl : 0 < prefixRate N.param l) :
    ∀ kind o, Fixes N kind o l := by
  sorry

/-- With vanishing initial logits every trained logit has a deterministic limit [MP:382–384, 593–597]. -/
theorem deterministic_logit (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (u : Routine d) (t : ℕ) (ξ : Input d) :
    ∃ a, AtLimit (logits N u t ξ) a := by
  sorry

/-- TP4 thm:main (4), including the deterministic trained logits [MP:172–175, 593–597]. -/
theorem deterministic_of_zero_r (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : N.param.r = 0) :
    (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧
    ∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a := by
  have hs : 1 / 2 < N.param.initCost (Fin.last _) := by
    linarith [initCost_of_r_zero hp.2.2 hr]
  exact ⟨initial_zero N hφ hp.1 hs, deterministic_logit N hφ hp hs⟩

end TensorEngine.TP4Class.Analytic
