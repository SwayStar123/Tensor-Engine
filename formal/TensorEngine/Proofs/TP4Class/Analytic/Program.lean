import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import TensorEngine.Proofs.CLT.LayeredPL
import TensorEngine.Proofs.NoRank.Initial.Master
import TensorEngine.Proofs.Programs.General.X.MlpT
import TensorEngine.Proofs.ProgramsModes.Initial
import TensorEngine.Proofs.TP4Class.Analytic.Observables
import TensorEngine.Soundness.Vec

noncomputable section
namespace TensorEngine.TP4Class.Analytic

open Filter Matrix MeasureTheory Programs Programs.NoRank.Initial Programs.NoRank
open scoped MatrixOrder Topology Interval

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
  have heq : (stacked fun c u => f (c ∘ e) (u ∘ g)) = fun x => stacked f fun j => x (idx j) := by
    funext x
    simp only [stacked, idx, Function.comp_def, Fin.append_left, Fin.append_right]
  obtain ⟨L, q, hL⟩ := h.pl_at
  exact ⟨L, q, by rw [heq]; exact hL⟩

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

/-- A segment kernel only depends on the stage through the kernel itself. -/
private theorem segmentKernel_congr {r R D A B : ℕ} (e : Fin r → Fin R) (offset : ℕ) {m m' : ℕ}
    (hm : m = m') (ha : offset + m ≤ A) (hb : offset + m ≤ B) (ha' : offset + m' ≤ A)
    (hb' : offset + m' ≤ B) (f : Kernel r D m) (f' : Kernel r D m') (hf : HEq f f') :
    segmentKernel e offset ha hb f = segmentKernel e offset ha' hb' f' := by
  subst hm
  cases hf
  rfl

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
    show IV.momV (fixed Q.ψ c) z.1 (Q.rows (offset + H) c z) (offset + b) =
      IV.momV (fixed P.ψ (c ∘ e)) z.1 (P.rows H (c ∘ e) z) b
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
      simp only [Program.rows] at hx
      simp only [Program.rows, IV.gvarsV, Fin.snoc_last, hm, ht, hx]
    · change Q.rows ((offset + b) + 1) c z i (segmentIndex offset (le_refl _) j).castSucc =
        P.rows (b + 1) (c ∘ e) z i j.castSucc
      simpa only [Program.rows, IV.gvarsV, Fin.snoc_castSucc] using ih hle i j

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
      simpa only [Program.rows, IV.gvarsV, Fin.snoc_castSucc] using ih h'

/-- The enclosing horizon does not alter earlier moments. -/
private theorem moments_prefix {M D r n : ℕ} (P : Program M D r) (c : Fin r → ℝ)
    (z : Programs.NoRank.Initial.Draw M D n) {b H j : ℕ} (h : b ≤ H) (hj : j ≤ b) :
    P.momentAt H c z j = P.momentAt b c z j := by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    show IV.momV (fixed P.ψ c) z.1 (P.rows H c z) j = IV.momV (fixed P.ψ c) z.1 (P.rows b c z) j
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
  · cases hm : P.mat j <;> simp [Program.input, joinTapes, hj, hm] <;> rfl
  · cases hm : Q.mat (j - offset) <;> simp [Program.input, joinTapes, hj, hm] <;> rfl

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
      have hj' : 0 + j < K + 1 := by omega
      simp only [R, joinTapes, dif_pos hj']
      exact segmentKernel_congr _ _ (Nat.zero_add j) _ _ _ _ _ _ (by rw [Nat.zero_add])
    have hL := segment_rows P R (Fin.castAdd s) 0 c z hLP (fun j hj => by
      have hj' : j < K + 1 := by omega
      have hi := joinTapes_input P Q (K + 1) (0 + j)
      rw [dif_pos (by omega)] at hi
      refine ⟨?_, ?_, ?_, hi.trans (segmentKernel_congr _ _ (Nat.zero_add j) _ _ _ _ _ _
        (by rw [Nat.zero_add]))⟩
      · simp only [R, joinTapes, Program.matIndex, Nat.zero_add, if_pos hj']
      · simp only [R, joinTapes, Nat.zero_add, if_pos hj']
      · simp only [R, joinTapes, Nat.zero_add, if_pos hj'])
    have hRQ (j : ℕ) (hj : j ≤ L) : R.ψ (K + 1 + j) =
        segmentKernel (Fin.natAdd r) (K + 1) (le_refl _) (le_refl _) (Q.ψ j) := by
      have hj' : ¬ K + 1 + j < K + 1 := by omega
      simp only [R, joinTapes, dif_neg hj']
      exact segmentKernel_congr _ _ (by omega) _ _ _ _ _ _
        (by rw [Nat.add_sub_cancel_left])
    have hR := segment_rows Q R (Fin.natAdd r) (K + 1) c z hRQ (fun j _ => by
      have hj' : ¬ K + 1 + j < K + 1 := by omega
      have hi := joinTapes_input P Q (K + 1) (K + 1 + j)
      rw [dif_neg hj'] at hi
      refine ⟨?_, ?_, ?_, hi.trans (segmentKernel_congr _ _ (by omega) _ _ _ _ _ _
        (by rw [Nat.add_sub_cancel_left]))⟩
      · simp only [R, joinTapes, Program.matIndex, if_neg hj', Nat.add_sub_cancel_left]
      · simp only [R, joinTapes, if_neg hj', Nat.add_sub_cancel_left]
      · simp only [R, joinTapes, if_neg hj', Nat.add_sub_cancel_left])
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
      · exact congrArg (Fin.append (c ∘ Fin.castAdd s)) (funext fun j : Fin (K + 1) => eL j.val (Nat.le_of_lt_succ j.isLt)).symm
      · exact congrArg (Fin.append (z.1 i)) (funext vL).symm
    · congr 1
      · exact congrArg (Fin.append (c ∘ Fin.natAdd r)) (funext fun j : Fin (L + 1) => eR j.val (Nat.le_of_lt_succ j.isLt)).symm
      · exact congrArg (Fin.append (z.1 i)) (funext (hR i)).symm

/-- Concatenate two finite programs with shared matrices and take a product Moment [TP4:1424–1440]. -/
theorem encode_row_gram (v w : Rows k d) (hv : EncodedRows N v) (hw : EncodedRows N w) :
    Represented N (fun _ z => Programs.Training.gram (v _ z) (w _ z)) := by
  obtain ⟨m, K, a, P, f, hP, hψ, hf, he⟩ :=
    encoded_zip N v w hv hw (· * ·) (fun _ _ _ hf hg => hf.mul hg)
  refine ⟨m, K, a, P, .test f, hP, hψ, hf, ?_⟩
  intro n hn z
  unfold Training.gram Program.eval
  exact congrArg (fun S : ℝ => S / n) (Finset.sum_congr rfl (fun i _ => he n hn z i))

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
  funext c u
  unfold segmentKernel rowIndex
  rw [index, index]
  rfl

/-- A zero shift into a segment of the same length acts as the identity. -/
private theorem segmentKernel_id_of_eq {r D b A : ℕ} (hA : A = b) (h1 : 0 + b ≤ A)
    (h2 : 0 + b ≤ A) (f : Kernel r D b) (f' : Kernel r D A) (hf : HEq f f') :
    segmentKernel id 0 h1 h2 f = f' := by
  subst hA
  cases hf
  exact segmentKernel_id _

/-- Earlier instructions of an appended tape are unchanged. -/
private theorem appendStep_input_le {M D r K j : ℕ} (P : Program M D r) (w : Option (Fin M))
    (f g : Kernel r D (K + 1)) (hj : j ≤ K) :
    (appendStep P K w f g).input j = P.input j := by
  simp only [Program.input, appendStep, if_pos hj]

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
        | none =>
          have h0 : (appendStep P K none f g).input (K + 1) = fun _ _ => 0 := by
            simp [Program.input, appendStep]
          rw [h0]
          exact (GenX.plx_const 0).pl
        | some w =>
          have h0 : (appendStep P K (some w) f g).input (K + 1) = f := by
            simp [Program.input, appendStep]
          rw [h0]
          exact hf
      · have h0 : (appendStep P K w f g).input j = fun _ _ => 0 := by
          cases hw : w <;> simp [Program.input, appendStep, hj, he]
        rw [h0]
        exact (GenX.plx_const 0).pl
  · intro j
    by_cases hj : j ≤ K
    · simpa only [appendStep, if_pos hj] using hψ j
    · by_cases he : j = K + 1
      · subst j
        have h0 : (appendStep P K w f g).ψ (K + 1) = g := by
          simp [appendStep]
        rw [h0]
        exact hg
      · have h0 : (appendStep P K w f g).ψ j = fun _ _ => 0 := by
          simp only [appendStep, if_neg hj, dif_neg he]
        rw [h0]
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
    have hj' : 0 + j ≤ K := by omega
    simp only [Q, appendStep, if_pos hj']
    exact (segmentKernel_id_of_eq (Nat.zero_add j) _ _ _ _ (by rw [Nat.zero_add])).symm
  have hh := segment_rows P Q id 0 c z hψ (fun j hj => by
    have hj' : 0 + j ≤ K := by omega
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp only [Q, Program.matIndex, appendStep, if_pos (Nat.le_of_lt hj), Nat.zero_add]
    · simp only [Q, appendStep, if_pos (Nat.le_of_lt hj), Nat.zero_add]
    · simp only [Q, appendStep, if_pos (Nat.le_of_lt hj), Nat.zero_add]
    · rw [appendStep_input_le P w f g hj']
      exact (segmentKernel_id_of_eq (Nat.zero_add j) _ _ _ _ (by rw [Nat.zero_add])).symm)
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

/-- Append either orientation of the same Gaussian matrix to an encoded row. -/
private theorem encoded_matrix_action {v : Rows k d} (hv : EncodedRows N v) (w : Fin k) (tr : Bool) :
    EncodedRows N (fun n z => if tr then Ops.linearT (1 / Real.sqrt n) (blk z.2 w) (v n z)
      else Ops.linear (1 / Real.sqrt n) (blk z.2 w) (v n z)) := by
  obtain ⟨r, K, a, P, f, hP, hψ, hf, he⟩ := hv
  let f' : Kernel r (d + 1) (K + 1) :=
    segmentKernel id 0 (Nat.zero_add (K + 1)).le (by omega) f
  let f₀ : Kernel r (d + 1) (K + 1) := fun _ _ => 0
  let Q₀ := appendStep P K (some w) f' f₀
  let Q : Program k (d + 1) r := { Q₀ with tr := fun j => if j = K + 1 then tr else Q₀.tr j }
  have hf' : Joint f' := joint_reindex hf _ _
  have hf₀ : Joint f₀ := (GenX.plx_const 0).pl
  have hreg := appendStep_regular P (some w) hP hψ hf' (Or.inl hf₀)
  let g : Test r (d + 1) (K + 2) := fun _ x => x (Fin.natAdd (d + 1) (Fin.last (K + 1)))
  refine ⟨r, K + 2, a, Q, g, hreg.1, hreg.2, ?_, ?_⟩
  · exact (GenX.plx_coord _).pl
  · intro n hn z i
    let c := fun j => (a j).value N n z
    show (if tr then Ops.linearT (1 / Real.sqrt n) (blk z.2 w) (v n z)
      else Ops.linear (1 / Real.sqrt n) (blk z.2 w) (v n z)) i =
      g (Fin.append c fun j => Q.momentAt (K + 2) c z ↑j) (Fin.append (z.1 i) (Q.rows (K + 2) c z i))
    have hg : g (Fin.append c fun j => Q.momentAt (K + 2) c z ↑j)
        (Fin.append (z.1 i) (Q.rows (K + 2) c z i)) = Q.rows (K + 2) c z i (Fin.last (K + 1)) := by
      simp only [g, Fin.append_right]
    rw [hg]
    have hlt : ¬ K + 1 ≤ K := by omega
    have hmi : Q.matIndex (K + 1) = w.castSucc := by
      simp [Q, Q₀, Program.matIndex, appendStep]
    have hmat : blk (zeroExtend z.2) (Q.matIndex (K + 1)) = blk z.2 w := by
      rw [hmi]
      funext i j
      simp only [blk, zeroExtend, Fin.snoc_castSucc]
    have hrows (b : ℕ) (hb : b ≤ K + 1) : Q.rows b c z = Q₀.rows b c z := by
      induction b with
      | zero => rfl
      | succ b ih =>
        have hr := ih (Nat.le_of_succ_le hb)
        have ht : Q.tr b = Q₀.tr b := if_neg (by omega)
        unfold Program.rows at hr ⊢
        simp only [IV.gvarsV, ht, hr]
        rfl
    have hx : IV.inpV Q.σ (fixed Q.input c) (fixed Q.ψ c) z.1
        (Q.rows (K + 1) c z) = v n z := by
      rw [hrows _ le_rfl]
      funext i
      rw [IV.inpV]
      change Q₀.σ (K + 1) * Q₀.input (K + 1) _ _ = _
      simp only [Q₀, Program.input, appendStep, if_neg hlt, if_pos rfl, dif_pos rfl, one_mul]
      exact (appendStep_args P (some w) f' f₀ f c z i).trans (he n hn z i).symm
    have ht : Q.tr (K + 1) = tr := if_pos rfl
    let A := blk (zeroExtend z.2) (Q.matIndex (K + 1))
    let x := IV.inpV Q.σ (fixed Q.input c) (fixed Q.ψ c) z.1 (Q.rows (K + 1) c z)
    have hout : Q.rows (K + 2) c z i (Fin.last (K + 1)) =
        (if tr then Ops.linearT (1 / Real.sqrt n) A x else Ops.linear (1 / Real.sqrt n) A x) i := by
      simp only [A, x, Program.rows, IV.gvarsV, Fin.snoc_last, ht]
    dsimp only [A, x] at hout
    rw [hout, hmat, hx]

/-- Multiply an encoded row by the normalized initial matrix at its original index. -/
private theorem encoded_matrix {v : Rows k d} (hv : EncodedRows N v) (w : Fin k) :
    EncodedRows N (fun n z i => Ops.linear (1 / Real.sqrt n) (blk z.2 w) (v n z) i) :=
  encoded_matrix_action N hv w false

/-- The first preactivation uses the fixed input fan-in. -/
private theorem weights_h_zero {n : ℕ} (w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) :
    w.h φ ξ 0 = Training.hid w.input ξ := by
  simp only [Weights.h, Fin.induction_zero]

/-- An internal forward instruction acts on the preceding activated row. -/
private theorem weights_h_succ {n : ℕ} (w : Weights k d n) (φ : ℝ → ℝ)
    (ξ : Input d) (l : Fin k) :
    w.h φ ξ l.succ = Ops.linear 1 (w.hidden l) (w.x φ ξ l.castSucc) := by
  simp only [Weights.h, Fin.induction_succ]
  rfl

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
    rw [hhidden j, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
    exact (one_div _).symm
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
  have hQ := appendStep_regular P (f := fun _ _ => 0) (g := f') none hP hψ
    (GenX.plx_const 0).pl (Or.inl hf')
  let h : Test r (d + 1) (K + 1) := fun c _ => c (Fin.natAdd r (Fin.last (K + 1)))
  let g : Kernel r (d + 1) (K + 2) := fun c u =>
    F (segmentKernel id 0 (Nat.zero_add (K + 2)).le (by omega) h c u)
  let R := appendStep Q (K + 1) none (fun _ _ => 0) g
  have hg : ParameterOnly g := by
    refine ⟨fun c => F (c (scalarIndex id 0 (Nat.zero_add (K + 2)).le
      (Fin.natAdd r (Fin.last (K + 1))))), hF.comp (continuous_apply _), ?_⟩
    intro c u
    rfl
  have hR := appendStep_regular Q (f := fun _ _ => 0) (g := g) none hQ.1 hQ.2
    (GenX.plx_const 0).pl (Or.inr hg)
  let o : Test r (d + 1) (K + 2) := fun c _ => c (Fin.natAdd r (Fin.last (K + 2)))
  refine ⟨r, K + 2, a, R, o, hR.1, hR.2, (GenX.plx_coord _).pl, ?_⟩
  intro n hn z i
  let c := fun j => (a j).value N n z
  have hnR : (n : ℝ) ≠ 0 := ne_of_gt (Nat.cast_pos.mpr hn)
  have hq : Q.momentAt (K + 1) c z (K + 1) = (∑ i, v n z i) / n := by
    show IV.momV (fixed Q.ψ c) z.1 (Q.rows (K + 1) c z) (K + 1) = _
    rw [IV.momV_eq (ψ := fixed Q.ψ c) z.1 (Q.rows (K + 1) c z) (K + 1), dif_pos le_rfl]
    have hj : ¬ K + 1 ≤ K := by omega
    apply congrArg (fun S : ℝ => S / n)
    apply Finset.sum_congr rfl
    intro v _
    have hψQ : Q.ψ (K + 1) = f' := by simp [Q, appendStep]
    change Q.ψ (K + 1) _ _ = _
    rw [hψQ]
    exact (appendStep_args P none (fun _ _ => 0) f' f c z v).trans (he n hn z v).symm
  show F ((∑ i, v n z i) / n) = o (Fin.append c fun j => R.momentAt (K + 2) c z ↑j)
    (Fin.append (z.1 i) (R.rows (K + 2) c z i))
  have ho : o (Fin.append c fun j => R.momentAt (K + 2) c z ↑j)
      (Fin.append (z.1 i) (R.rows (K + 2) c z i)) = R.momentAt (K + 2) c z (K + 2) := by
    simp only [o, Fin.append_right, Fin.val_last]
  rw [ho]
  show _ = IV.momV (fixed R.ψ c) z.1 (R.rows (K + 2) c z) (K + 2)
  rw [IV.momV_eq (ψ := fixed R.ψ c) z.1 (R.rows (K + 2) c z) (K + 2), dif_pos le_rfl]
  have hj : ¬ K + 2 ≤ K + 1 := by omega
  have hs (v : Fin n) : fixed R.ψ c (K + 2)
      (fun j : Fin (K + 2) => R.momentAt (K + 2) c z j.val)
      (Fin.append (z.1 v) (R.rows (K + 2) c z v)) = F (Q.momentAt (K + 1) c z (K + 1)) := by
    have hψR : R.ψ (K + 2) = g := by simp [R, appendStep]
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
    have h := ((hasDerivAt_id t).mul_const (b - a)).const_add a
    have e : y = fun t => a + id t * (b - a) := by
      funext t
      simp only [y, id]
      ring
    rw [e]
    convert h using 1
    ring
  have hd (t : ℝ) : HasDerivAt (fun t => φ (y t)) (deriv φ (y t) * (b - a)) t :=
    (hφ.1 (y t)).hasDerivAt.comp t (hy t)
  obtain ⟨C, p, hp⟩ := hφ.2 (deriv φ) (by simp)
  have hc : Continuous (deriv φ) := by
    exact hp.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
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
    exact hC.continuous.comp (continuous_pi fun _ : Fin 1 => continuous_id)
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
              (by linarith [hnorm t ht0 ht.2 x, hnorm t ht0 ht.2 y]) _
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
  have key := LocPL.comp_pl h (Θ := ℝ) (θ₀ := 0) (F := fun j _ x => if j = 0 then f x else g x)
    hcoord
  unfold GenX.Plx
  simpa using key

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

/-- Broadcast the empirical inner product through a scalar moment. -/
private theorem encoded_gram_rows {v w : Rows k d} (hv : EncodedRows N v) (hw : EncodedRows N w) :
    EncodedRows N (fun n z _ => Training.gram (v n z) (w n z)) :=
  encoded_feedback N (encoded_mul N hv hw) id continuous_id

/-- Restore the two width factors when turning the output Grams into sums [MP:498–509]. -/
private theorem scaled_readout_grams {n : ℕ} (hn : 0 < n) (p : AbcParam (k + 1))
    (z : Draw k d n) (w : Weights k d n) (φ : ℝ → ℝ) (ξ : Input d) (e : ℝ) :
    let s := p.initCost (Fin.last _)
    let q := p.stepCost (Fin.last _)
    let w₀ := initWeights p z
    let x := w.x φ ξ (Fin.last k)
    widthScale n (q - 1) * Training.gram (fun i => (w.readout i - w₀.readout i) / widthScale n q) x =
        readoutUpdate w₀ w φ ξ ∧
      widthScale n (s + e - 1) * Training.gram (Training.ve z.1)
        (fun i => (x i - w₀.x φ ξ (Fin.last k) i) / widthScale n e) = readoutOnFeatureChange w₀ w φ ξ := by
  constructor
  · unfold Training.gram readoutUpdate
    rw [widthScale_mean hn, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    field_simp [widthScale_ne hn (p.stepCost (Fin.last _))] <;> ring
  · unfold Training.gram readoutOnFeatureChange
    rw [widthScale_mean hn, widthScale_add hn, Finset.mul_sum]
    apply Finset.sum_congr rfl
    intro i _
    change widthScale n _ * widthScale n e * (Training.ve z.1 i * (_ / widthScale n e)) =
      widthScale n (p.initCost (Fin.last _)) * Training.ve z.1 i * _
    field_simp [widthScale_ne hn e] <;> ring

/-- The continuous loss derivative reads the logit through scalar-only feedback [MP:382–384]. -/
private theorem encoded_loss_slope (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ)
    (ht : ForwardEncoding N u t) :
    EncodedRows N (fun _ z _ => deriv (u.loss t) ((state N u t z).f N.act (u.sample t))) := by
  let ξ := u.sample t
  let l := Fin.last k
  let e := prefixRate N.param l
  let s := N.param.initCost (Fin.last _)
  let q := N.param.stepCost (Fin.last _)
  have he : e = N.param.r := by simp [e, l, prefixRate, AbcParam.r, Fin.le_last]
  have hq : 0 ≤ q - 1 := sub_nonneg.mpr hp.2.2.1
  have hs : 0 ≤ s + e - 1 := by
    rw [he]
    exact sub_nonneg.mpr hp.2.2.2
  have hA := encoded_mul N (encoded_register N (.scale _ hq))
    (encoded_gram_rows N ht.readout (ht.feature l ξ))
  have hB := encoded_mul N (encoded_register N (.scale _ hs))
    (encoded_gram_rows N (encoded_readout_column N) (ht.changeRow .post l ξ))
  have hlog : EncodedRows N (fun _ z _ => (state N u t z).f N.act ξ) := by
    apply encoded_congr N (encoded_add N (encoded_register N (.initial ξ)) (encoded_add N hA hB))
    intro n hn z i
    let w₀ := initWeights N.param z
    let w := state N u t z
    have h := scaled_readout_grams hn N.param z w N.act ξ e
    calc
      _ = initialLogit N ξ n z + (readoutUpdate w₀ w N.act ξ + readoutOnFeatureChange w₀ w N.act ξ) :=
        congrArg (fun y => initialLogit N ξ n z + y) (congrArg₂ (· + ·) h.1 h.2)
      _ = w.f N.act ξ := by
        rw [← logit_change w₀ w N.act ξ]
        change w₀.f N.act ξ + (w.f N.act ξ - w₀.f N.act ξ) = w.f N.act ξ
        ring
  apply encoded_congr N (encoded_feedback N hlog (deriv (u.loss t)) (u.continuousGrad t))
  intro n hn z i
  rw [mean_const hn]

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
  -- MP:357–361 uses preactivation adjoints in the weight updates (TP4 notes §9a-9).
  let B (j : ℕ) (l : Layer k) : Rows k d :=
    fun n z i => (w z j).back N.act (u.sample j) l i / widthScale n m
  let G (j : ℕ) : Rows k d :=
    fun _ z _ => deriv (u.loss j) ((w z j).f N.act (u.sample j))
  have hr (l : Layer k) (a : Layer k) (ha : a ≤ l) : ρ l ≤ e a :=
    Finset.inf'_le p.layerR (s := Finset.univ.filter (· ≤ l))
      (Finset.mem_filter.mpr ⟨Finset.mem_univ a, ha⟩)
  have hglobal (a : Layer k) : p.r ≤ e a := Finset.inf'_le _ (Finset.mem_univ _)
  have hρ (l : Layer k) : p.r ≤ ρ l :=
    (Finset.le_inf'_iff _ _).2 (fun a _ => hglobal a)
  have hρ₀ (l : Layer k) : 0 ≤ ρ l := le_trans hp.2.1 (hρ l)
  have hρstep (l : Fin k) : ρ l.succ ≤ ρ l.castSucc :=
    (Finset.le_inf'_iff _ _).2 (fun a ha => hr l.succ a ((Finset.mem_filter.mp ha).2.trans
      (show l.castSucc ≤ l.succ from Nat.le_succ _)))
  have hefirst : e 0 = p.stepCost 0 + m := by
    simp only [e, AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator, Fin.val_zero, eq_self, ↓reduceIte, Fin.castSucc_zero]
    dsimp only [m, s, q]
    ring
  have heinner (l : Fin k) : e l.succ = p.stepCost l.succ.castSucc + m - 1 := by
    simp only [e, AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator, Fin.val_succ,
      Nat.add_one_ne_zero, if_false]
    dsimp only [m, s, q]
    ring
  have hprev (j : ℕ) (hj : j < T) : ForwardEncoding N u j ∧ BackEncoding N u j :=
    past j (Nat.le_of_lt_succ hj)
  have epow (a : ℝ) (ha : 0 ≤ a) :
      EncodedRows N (fun n _ _ => widthScale n a) :=
    encoded_register N (.scale a ha)
  have eG (j : ℕ) (hj : j < T) : EncodedRows N (G j) :=
    encoded_loss_slope N hp u j (hprev j hj).1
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
          (encoded_gram_rows N ((hprev j hj).1.feature l.castSucc (u.sample j)) ih.1)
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
        rw [h, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
        exact (one_div _).symm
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
        have hx' := hx v
        simp only [initWeights] at hx'
        rw [hx']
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

/-- One transposed SGD correction contracts the two adjoints on their shared row index [MP:357,469–495]. -/
private theorem transpose_step_apply {n : ℕ} (hn : 0 < n) (p : AbcParam (k + 1))
    (w : Weights k d n) (φ : ℝ → ℝ) (u : Routine d) (j : ℕ) (l : Fin k)
    (v : Fin n → ℝ) (i : Fin n) (m : ℝ) :
    Ops.linearT 1 ((w.step φ p u j).hidden l) v i =
      Ops.linearT 1 (w.hidden l) v i +
        (-u.η * deriv (u.loss j) (w.f φ (u.sample j)) * w.x φ (u.sample j) l.castSucc i) *
        (widthScale n (p.stepCost l.succ.castSucc + m - 1) *
          Training.gram (fun a => w.back φ (u.sample j) l.succ a / widthScale n m) v) := by
  rw [Training.gram, widthScale_mean hn, widthScale_add hn]
  simp only [Weights.step, Ops.linearT_apply, mul_one, mul_sub, Finset.sum_sub_distrib, Finset.mul_sum]
  rw [sub_eq_add_neg, ← Finset.sum_neg_distrib]
  apply congrArg (fun x : ℝ => (∑ a, v a * w.hidden l a i) + x)
  apply Finset.sum_congr rfl
  intro a _
  field_simp [widthScale_ne hn m] <;> ring

/-- Replay the trained transpose on a fixed encoded row, one past rank-one update at a time. -/
private theorem encoded_hidden_transpose (hp : N.param.Pseudostable) (u : Routine d) (l : Fin k)
    {v : Rows k d} (hv : EncodedRows N v) (t : ℕ)
    (past : ∀ j, j < t → ForwardEncoding N u j ∧ BackEncoding N u j) :
    EncodedRows N (fun n z => Ops.linearT 1 ((state N u t z).hidden l) (v n z)) := by
  induction t with
  | zero =>
    apply encoded_congr N (encoded_matrix_action N hv l true)
    intro n hn z i
    have hl : N.param.initCost l.succ.castSucc = 1 / 2 := by
      simpa [AbcParam.firstIndicator] using hp.1.1 l.succ
    have hscale : widthScale n (N.param.initCost l.succ.castSucc) = 1 / Real.sqrt n := by
      rw [hl, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
      exact (one_div _).symm
    change Ops.linearT (1 / Real.sqrt n) (blk z.2 l) (v n z) i =
      Ops.linearT 1 ((initWeights N.param z).hidden l) (v n z) i
    simp only [Ops.linearT_apply, initWeights, hscale, mul_one, Finset.sum_mul]
    exact Finset.sum_congr rfl fun a _ => by ring
  | succ j ih =>
    let m := min (N.param.initCost (Fin.last _)) (N.param.stepCost (Fin.last _))
    let e := N.param.stepCost l.succ.castSucc + m - 1
    have hrate : N.param.layerR l.succ = e := by
      simp only [AbcParam.layerR, AbcParam.bodyCost, AbcParam.firstIndicator, Fin.val_succ,
        Nat.add_one_ne_zero, if_false, add_zero, e, m]
      ring
    have hmin : N.param.r ≤ N.param.layerR l.succ := Finset.inf'_le _ (Finset.mem_univ _)
    have he : 0 ≤ e := (le_trans hp.2.1 hmin).trans_eq hrate
    obtain ⟨hf, hb⟩ := past j (Nat.lt_succ_self j)
    have hleft := encoded_mul N (encoded_mul N (encoded_const N (-u.η)) (encoded_loss_slope N hp u j hf))
      (hf.feature l.castSucc (u.sample j))
    have hright := encoded_mul N (encoded_register N (.scale e he))
      (encoded_gram_rows N (hb l.succ (u.sample j)) hv)
    apply encoded_congr N (encoded_add N (ih fun a ha => past a (Nat.lt_succ_of_lt ha))
      (encoded_mul N hleft hright))
    intro n hn z i
    exact (transpose_step_apply hn N.param (state N u j z) N.act u j l (v n z) i m).symm

/-- Transposed propagation uses the current forward rows and only earlier SGD updates [MP:469–495]. -/
theorem encode_backward (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ)
    (now : ForwardEncoding N u t) (past : ∀ j, j < t → ForwardEncoding N u j ∧ BackEncoding N u j) :
    BackEncoding N u t := by
  let s := N.param.initCost (Fin.last _)
  let q := N.param.stepCost (Fin.last _)
  let m := min s q
  have hread : EncodedRows N (fun n z i => (state N u t z).readout i / widthScale n m) := by
    have hs : 0 ≤ s - m := sub_nonneg.mpr (min_le_left _ _)
    have hq : 0 ≤ q - m := sub_nonneg.mpr (min_le_right _ _)
    apply encoded_congr N (encoded_add N
      (encoded_mul N (encoded_register N (.scale _ hs)) (encoded_readout_column N))
      (encoded_mul N (encoded_register N (.scale _ hq)) now.readout))
    intro n hn z i
    let v := Training.ve z.1 i
    let r := (state N u t z).readout i
    change widthScale n (s - m) * v + widthScale n (q - m) *
      ((r - widthScale n s * v) / widthScale n q) = r / widthScale n m
    have ratio (a : ℝ) : widthScale n (a - m) = widthScale n a / widthScale n m :=
      (eq_div_iff (widthScale_ne hn m)).2 ((mul_comm _ _).trans (widthScale_factor hn a m).symm)
    rw [ratio s, ratio q]
    field_simp [widthScale_ne hn m, widthScale_ne hn q] <;> ring
  intro l ξ
  have gate (a : Layer k) : EncodedRows N (fun _ z i => deriv N.act ((state N u t z).h N.act ξ a i)) := by
    let e := prefixRate N.param a
    have he : 0 ≤ e := (Finset.le_inf'_iff _ _).2 fun b _ =>
      le_trans hp.2.1 (Finset.inf'_le N.param.layerR (Finset.mem_univ b))
    have hpre : EncodedRows N (fun _ z i => (state N u t z).h N.act ξ a i) := by
      apply encoded_congr N (encoded_add N (encoded_initial_pre N hφ hp.1 a ξ)
        (encoded_mul N (encoded_register N (.scale e he)) (now.changeRow .pre a ξ)))
      intro n hn z i
      let h₀ := (initWeights N.param z).h N.act ξ a i
      let h := (state N u t z).h N.act ξ a i
      change h₀ + widthScale n e * ((h - h₀) / widthScale n e) = h
      field_simp [widthScale_ne hn e] <;> ring
    exact encoded_map N hpre (deriv N.act) (hφ.2 (deriv N.act) (by simp))
  induction l using Fin.reverseInduction
  · apply encoded_congr N (encoded_mul N hread (gate (Fin.last k)))
    intro n hn z i
    simp only [Weights.back, Fin.reverseInduction_last]
    ring
  · rename_i l ih
    have hprop := encoded_hidden_transpose N hp u l ih t past
    apply encoded_congr N (encoded_mul N hprop (gate l.castSucc))
    intro n hn z i
    let w := state N u t z
    let b := w.back N.act ξ l.succ
    let c := widthScale n m
    have hrec : w.back N.act ξ l.castSucc i =
        Ops.linearT 1 (w.hidden l) b i * deriv N.act (w.h N.act ξ l.castSucc i) := by
      unfold Weights.back
      rw [Fin.reverseInduction_castSucc]
      rfl
    have hb : (fun a => b a / c) = fun a => c⁻¹ * b a :=
      funext fun a => by rw [div_eq_mul_inv, mul_comm]
    change Ops.linearT 1 (w.hidden l) (fun a => b a / c) i * deriv N.act (w.h N.act ξ l.castSucc i) =
      w.back N.act ξ l.castSucc i / c
    rw [hb, Ops.linearT_smul, hrec, div_eq_mul_inv]
    ring

theorem encode_stage (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d) (t : ℕ) :
    ForwardEncoding N u t ∧ BackEncoding N u t := by
  induction t using Nat.strong_induction_on with
  | _ t past =>
    have now : ForwardEncoding N u t := by
      cases t with
      | zero => exact encode_initial_forward N hφ hp.1 u
      | succ t => exact encode_next_forward N hφ hp u t (fun j hj => past j (Nat.lt_succ_of_le hj))
    exact ⟨now, encode_backward N hφ hp u t now past⟩

/-- The first preactivation reads the input columns and later ones read the last matrix result. -/
private def initPreRow (ξ : Input d) : (j : ℕ) → (Fin (d + 1 + j) → ℝ) → ℝ
  | 0 => Training.hrow ξ
  | j + 1 => fun u => u (Fin.natAdd (d + 1) (Fin.last j))

/-- The untrained body uses each hidden matrix once in forward orientation. -/
private def initProgram (ξ : Input d) : Program k (d + 1) 0 where
  mat j := if hj : j < k then some ⟨j, hj⟩ else none
  tr _ := false
  σ _ := 1
  φ j _ u := N.act (initPreRow ξ j u)
  ψ _ _ _ := 0

/-- Precomposition by the coordinates read in the untrained body preserves PL regularity. -/
private theorem initPreRow_pl (ξ : Input d) (a j : ℕ) :
    GenX.Plx (fun u : Fin (a + (d + 1 + j)) → ℝ =>
      initPreRow ξ j (fun i => u (Fin.natAdd a i))) := by
  cases j with
  | zero =>
      change GenX.Plx (fun u : Fin (a + (d + 1)) → ℝ =>
        (∑ j : Fin d, u (Fin.natAdd a j.castSucc) * ξ j) * (1 / Real.sqrt d))
      refine LocPL.mul (LocPL.finset_sum
        (F := fun (j : Fin d) (_ : ℝ) (u : Fin (a + (d + 1)) → ℝ) =>
          u (Fin.natAdd a j.castSucc) * ξ j) _ fun j _ => ?_) (GenX.plx_const _)
      exact LocPL.mul (GenX.plx_coord _) (GenX.plx_const _)
  | succ j => exact GenX.plx_coord _

/-- The fresh-matrix instructions compute the actual hidden preactivations. -/
private theorem initProgram_pre (hi : N.param.InitStable) (ξ : Input d) {n : ℕ}
    (z : Draw k d n) (l : Layer k) (i : Fin n) :
    let c : Fin 0 → ℝ := Fin.elim0
    initPreRow ξ l.val (Fin.append (z.1 i) ((initProgram N ξ).rows l.val c z i)) =
      (initWeights N.param z).h N.act ξ l i := by
  induction l using Fin.induction generalizing i with
  | zero =>
      have h := hi.1 (0 : Layer k)
      change N.param.initCost 0 = (1 - AbcParam.firstIndicator (0 : Layer k)) / 2 at h
      have h0 : (1 - AbcParam.firstIndicator (0 : Layer k)) / 2 = 0 := by
        norm_num [AbcParam.firstIndicator]
      rw [h0] at h
      have hcols (u : Fin (d + 1) → ℝ) (v : Fin 0 → ℝ) : Fin.append u v = u := by
        funext j
        exact Fin.append_left u v j
      simp only [Fin.val_zero, initPreRow, Training.hrow, hcols, Weights.h, Fin.induction_zero,
        Training.hid, Ops.linear_apply, initWeights, h, widthScale, neg_zero, Real.rpow_zero,
        one_mul, Training.Ue]
  | succ j ih =>
      have h := hi.1 j.succ
      have h1 : (1 - AbcParam.firstIndicator j.succ) / 2 = (1 / 2 : ℝ) := by
        simp [AbcParam.firstIndicator, Fin.val_succ]
      rw [h1] at h
      have hr : widthScale n (1 / 2) = 1 / Real.sqrt n := by
        rw [widthScale, Real.rpow_neg (by positivity), Real.sqrt_eq_rpow]
        exact (one_div _).symm
      simp only [Fin.val_succ, initPreRow, Fin.append_right, Program.rows, IV.gvarsV, Fin.snoc_last,
        initProgram, Bool.false_eq_true, if_false, Program.matIndex, dif_pos j.isLt,
        Program.input, IV.inpV, fixed, one_mul, Weights.h, Fin.induction_succ, initWeights, h,
        hr, Ops.linear_apply, blk, zeroExtend, Fin.snoc_castSucc, mul_one]
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun v _ => ?_
      have hv := ih v
      change initPreRow ξ j.val (Fin.append (z.1 v)
        ((initProgram N ξ).rows j.val Fin.elim0 z v)) = _ at hv
      change blk z.2 j i v *
        N.act (initPreRow ξ j.val (Fin.append (z.1 v) ((initProgram N ξ).rows j.val Fin.elim0 z v))) *
          (1 / Real.sqrt n) =
        (1 / Real.sqrt n) * blk z.2 j i v * N.act ((initWeights N.param z).h N.act ξ j.castSucc v)
      rw [hv]
      ring

/-- Each coordinate of the width product has the independent standard row and matrix laws. -/
private theorem widthLaw_gaussianDraws (k d : ℕ) :
    GaussianDraws (fun _ => widthLaw k d) (0 : Fin (d + 1) → ℝ) 1 (fun n z => z n) := by
  refine ⟨Matrix.PosSemidef.one, fun n => measurable_pi_apply n, fun n => ?_⟩
  rw [show widthLaw k d = Measure.infinitePi (drawLaw k d) from rfl, Measure.infinitePi_map_eval]
  have hrow : IV.ivRow (0 : Fin (d + 1) → ℝ) 1 = stdPi (d + 1) := by
    rw [IV.ivRow_eq]
    have hid : (fun u : Fin (d + 1) → ℝ =>
        (0 : Fin (d + 1) → ℝ) + CFC.sqrt (1 : Matrix (Fin (d + 1)) (Fin (d + 1)) ℝ) *ᵥ u) = id := by
      funext u
      simp [CFC.sqrt_one]
    rw [hid, Measure.map_id]
  simp only [drawLaw, Limits.weightLaw, IV.ivLaw, hrow, stdPi]

/-- A PL test of a preactivation stays PL after selecting its input coordinates. -/
private theorem initTest_pl (ξ : Input d) (a j : ℕ) (g : ℝ → ℝ)
    (hg : GenX.Plx (fun u : Fin 1 → ℝ => g (u 0))) :
    GenX.Plx (fun u : Fin (a + (d + 1 + j)) → ℝ => g (initPreRow ξ j (fun i => u (Fin.natAdd a i)))) := by
  obtain ⟨C, p, h⟩ := hg.pl
  exact LocPL.comp_pl h (F := fun _ (_ : ℝ) u => initPreRow ξ j (fun i => u (Fin.natAdd a i)))
    (fun _ => initPreRow_pl ξ a j)

/-- Every hidden preactivation test has an almost-sure empirical second moment. -/
private theorem initTestEnergy (hφ : Smooth N.act) (hi : N.param.InitStable) (ξ : Input d)
    (l : Layer k) (g : ℝ → ℝ) (hg : GenX.Plx (fun u : Fin 1 → ℝ => g (u 0))) :
    ∃ a, AtLimit (fun n z => (∑ i, g ((initWeights N.param z).h N.act ξ l i) ^ 2) / n) a := by
  obtain ⟨C, m, hact⟩ := hφ.2 N.act (by simp)
  let P := initProgram N ξ
  let c : Fin 0 → ℝ := Fin.elim0
  have hP (j : ℕ) (hj : j < l.val) : Joint (P.input j) := by
    have hjk : j < k := lt_of_lt_of_le hj (Nat.le_of_lt_succ l.isLt)
    simpa only [P, initProgram, Program.input, dif_pos hjk, Joint, stacked] using
      (initTest_pl ξ (0 + j) j N.act (LocPL.of_pl hact)).pl
  have hψ (j : ℕ) : Joint (P.ψ j) ∨ ParameterOnly (P.ψ j) :=
    Or.inr ⟨fun _ => 0, continuous_const, fun _ _ => rfl⟩
  let o : Readout 0 (d + 1) l.val := .test (fun _ u => g (initPreRow ξ l.val u) ^ 2)
  have ho : o.Regular := (GenX.plx_sq (initTest_pl ξ (0 + (l.val + 1)) l.val g hg)).pl
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  refine ⟨P.limit 0 1 o c, ?_⟩
  filter_upwards [master_initial_ae P 0 1 hP (fun j _ => hψ j) (widthLaw k d)
    (fun n z => z n) (widthLaw_gaussianDraws k d) (fun _ _ => c) c
    (ae_of_all _ fun _ => tendsto_const_nhds) o ho] with z hz
  apply hz.congr
  intro n
  change (∑ i, g (initPreRow ξ l.val (Fin.append ((z n).1 i) (P.rows l.val c (z n) i))) ^ 2) / n = _
  congr 1
  exact Finset.sum_congr rfl fun i _ =>
    congrArg (fun x => g x ^ 2) (initProgram_pre N hi ξ (z n) l i)

/-- The untrained body's final empirical feature energy has a finite almost-sure limit. -/
private theorem initFeatureEnergy (hφ : Smooth N.act) (hi : N.param.InitStable) (ξ : Input d) :
    ∃ a, AtLimit (fun _ z => Training.gram
      ((initWeights N.param z).x N.act ξ (Fin.last k))
      ((initWeights N.param z).x N.act ξ (Fin.last k))) a := by
  obtain ⟨C, m, hact⟩ := hφ.2 N.act (by simp)
  have hg : GenX.Plx (fun u : Fin 1 → ℝ => N.act (u 0)) := LocPL.of_pl hact
  simpa only [Training.gram, Weights.x, pow_two] using initTestEnergy N hφ hi ξ (Fin.last k) N.act hg

/-- A fixed positive width power eventually dominates a standard Gaussian on each path. -/
private theorem gaussianPowerTail {e : ℝ} (he : 0 < e) :
    Rate.SummableRate (fun n : ℕ => ProbabilityTheory.gaussianReal 0 1 {g | (n : ℝ) ^ e < |g|}) := by
  obtain ⟨m, hm⟩ := exists_nat_gt (2 / e)
  have hm' : (2 : ℝ) ≤ e * (m : ℝ) := by
    have h := (div_lt_iff₀ he).1 hm
    simpa only [mul_comm] using h.le
  let f : ℝ → ℝ := fun x => |x| ^ m
  let C : ℝ := ∫ x, f x ∂ProbabilityTheory.gaussianReal 0 1
  have hi : Integrable f (ProbabilityTheory.gaussianReal 0 1) :=
    Limits.integrable_abs_pow_gaussian m 1
  apply Rate.rateIdeal_summableRate.ofReal_inv_sq (C := C) (fun _ => prob_le_one)
  intro n hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hn1 : (1 : ℝ) ≤ n := by exact_mod_cast (Nat.succ_le_of_lt hn)
  have hn2 : (0 : ℝ) < (n : ℝ) ^ 2 := by positivity
  have hpow : (n : ℝ) ^ 2 ≤ ((n : ℝ) ^ e) ^ m := by
    calc
      (n : ℝ) ^ 2 = (n : ℝ) ^ (2 : ℝ) := (Real.rpow_natCast _ _).symm
      _ ≤ (n : ℝ) ^ (e * (m : ℝ)) := Real.rpow_le_rpow_of_exponent_le hn1 hm'
      _ = ((n : ℝ) ^ e) ^ m := by rw [Real.rpow_mul hn'.le, Real.rpow_natCast]
  refine (measure_mono (t := {x | ENNReal.ofReal ((n : ℝ) ^ 2) ≤ ENNReal.ofReal (f x)}) ?_).trans ?_
  · intro x hx
    exact ENNReal.ofReal_le_ofReal (hpow.trans
      (pow_le_pow_left₀ (Real.rpow_nonneg hn'.le _) (le_of_lt hx) m))
  · have hmeas : AEMeasurable (fun x => ENNReal.ofReal (f x)) (ProbabilityTheory.gaussianReal 0 1) := by
      dsimp [f]
      fun_prop
    have h := meas_ge_le_lintegral_div hmeas (ENNReal.ofReal_pos.2 hn2).ne' ENNReal.ofReal_ne_top
    rw [← ofReal_integral_eq_lintegral_ofReal hi (ae_of_all _ fun x => by dsimp [f]; positivity),
      ← ENNReal.ofReal_div_of_pos hn2] at h
    exact h

/-- The initialized body depends only on the input columns and hidden matrices. -/
private theorem initFeature_snoc {n : ℕ} (ξ : Input d) (E : Fin n → Fin d → ℝ)
    (v : Fin n → ℝ) (W : Idx k n → ℝ) :
    (initWeights N.param (snocCol (E, v), W)).x N.act ξ =
      (initWeights N.param (snocCol (E, fun _ => 0), W)).x N.act ξ := by
  have hEq : ∀ l,
      (initWeights N.param (snocCol (E, v), W)).h N.act ξ l =
        (initWeights N.param (snocCol (E, fun _ => 0), W)).h N.act ξ l := by
    intro l
    induction l using Fin.induction with
    | zero =>
        simp only [Weights.h, Fin.induction_zero, initWeights, Training.Ue, snocCol,
          Fin.snoc_castSucc]
    | succ j ih =>
        simp only [Weights.h, Fin.induction_succ, initWeights] at ih ⊢
        rw [ih]
  funext l i
  exact congrArg (fun a : Fin n → ℝ => N.act (a i)) (hEq l)

/-- Fixed-width preactivations are continuous functions of the weight draw. -/
private theorem continuous_initPre (hφ : Smooth N.act) (ξ : Input d) (n : ℕ) (l : Layer k) :
    ∀ i : Fin n, Continuous (fun z : Draw k d n => (initWeights N.param z).h N.act ξ l i) := by
  induction l using Fin.induction with
  | zero =>
      intro i
      simp only [Weights.h, Fin.induction_zero, Training.hid, Ops.linear_apply, initWeights, Training.Ue]
      fun_prop
  | succ j ih =>
      intro i
      simp only [Weights.h, Fin.induction_succ, Ops.linear_apply, initWeights]
      refine (continuous_finset_sum _ fun v _ => ?_).mul continuous_const
      have hW : Continuous (fun z : Draw k d n =>
          widthScale n (N.param.initCost j.succ.castSucc) * blk z.2 j i v) := by
        unfold blk
        fun_prop
      exact hW.mul (hφ.1.continuous.comp (ih v))

/-- Fixed-width features are continuous in the Gaussian arrays. -/
private theorem continuous_initFeature (hφ : Smooth N.act) (ξ : Input d) (n : ℕ) (l : Layer k) (i : Fin n) :
    Continuous (fun z : Draw k d n => (initWeights N.param z).x N.act ξ l i) := by
  exact hφ.1.continuous.comp (continuous_initPre N hφ ξ n l i)

/-- Pack the independent readout column beside the Gaussian input matrix. -/
private def initReadoutJoin {k d n : ℕ}
    (p : ((Fin n → Fin d → ℝ) × (Idx k n → ℝ)) × (Fin n → ℝ)) : Draw k d n :=
  (snocCol (p.1.1, p.2), p.1.2)

/-- Packing the independent body and readout gives the original initialization law. -/
private theorem initReadoutJoin_mp (k d n : ℕ) : MeasurePreserving initReadoutJoin
    (((Limits.weightLaw n d).prod (matsLaw k n)).prod (stdPi n)) (drawLaw k d n) := by
  let μ := Limits.weightLaw n d
  let ν := matsLaw k n
  let γ := stdPi n
  have ha := measurePreserving_prodAssoc μ ν γ
  have hb := (MeasurePreserving.id μ).prod (Measure.measurePreserving_swap (μ := ν) (ν := γ))
  have hc := (measurePreserving_prodAssoc μ γ ν).symm MeasurableEquiv.prodAssoc
  exact ((measurePreserving_snocCol n d).prod (MeasurePreserving.id ν)).comp (hc.comp (hb.comp ha))

/-- The readout tail conditional on the initialized body is a one-dimensional normal tail. -/
private theorem initReadout_tail (hφ : Smooth N.act) (ξ : Input d) {n : ℕ} (hn : 0 < n)
    (e : ℝ) :
    let s := N.param.initCost (Fin.last (k + 1))
    drawLaw k d n {z | widthScale n (s - e) *
      Real.sqrt (∑ i, ((initWeights N.param z).x N.act ξ (Fin.last k) i) ^ 2) <
      |initialLogit N ξ n z|}
      ≤ ProbabilityTheory.gaussianReal 0 1 {g | (n : ℝ) ^ e < |g|} := by
  let μ := Limits.weightLaw n d
  let ν := matsLaw k n
  let γ := stdPi n
  let s := N.param.initCost (Fin.last (k + 1))
  let v (z : Draw k d n) := (initWeights N.param z).x N.act ξ (Fin.last k)
  let B : Set (Draw k d n) :=
    {z | widthScale n (s - e) * Real.sqrt (∑ i, (v z i) ^ 2) < |initialLogit N ξ n z|}
  let join := @initReadoutJoin k d n
  have hjoin : MeasurePreserving join ((μ.prod ν).prod γ) (drawLaw k d n) := initReadoutJoin_mp k d n
  have hV (i : Fin n) : Measurable (fun z => v z i) :=
    (continuous_initFeature N hφ ξ n (Fin.last k) i).measurable
  have hlog : ∀ z, initialLogit N ξ n z = (∑ i, Training.ve z.1 i * v z i) * widthScale n s := by
    intro z
    simp only [initialLogit, Weights.f, Ops.linear_apply, mul_one]
    change (∑ i, (widthScale n s * Training.ve z.1 i) * v z i) = _
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun _ _ => by ring
  have hv (i : Fin n) : Measurable (fun z : Draw k d n => Training.ve z.1 i) := by
    unfold Training.ve
    fun_prop
  have hlogm : Measurable (fun z => initialLogit N ξ n z) := by
    simp_rw [hlog]
    exact (Finset.measurable_sum _ fun i _ => (hv i).mul (hV i)).mul_const _
  have hB : MeasurableSet B :=
    measurableSet_lt ((Real.continuous_sqrt.measurable.comp
      (Finset.measurable_sum _ fun i _ => (hV i).pow_const 2)).const_mul _) hlogm.abs
  change drawLaw k d n B ≤ _
  rw [← hjoin.map_eq, Measure.map_apply hjoin.measurable hB, Measure.prod_apply (hjoin.measurable hB)]
  refine (lintegral_mono (g := fun _ =>
    ProbabilityTheory.gaussianReal 0 1 {g | (n : ℝ) ^ e < |g|}) fun p => ?_).trans_eq (by simp)
  let a := v (snocCol (p.1, fun _ => 0), p.2)
  let A := Real.sqrt (∑ i, a i ^ 2)
  let F (u : Fin n → ℝ) := (∑ i, u i * a i) * widthScale n s
  let T : Set ℝ := {y | widthScale n (s - e) * A < |y|}
  have hslice : Prod.mk p ⁻¹' (join ⁻¹' B) = F ⁻¹' T := by
    ext u
    have hv : v (join (p, u)) = a := congrFun (initFeature_snoc N ξ p.1 u p.2) (Fin.last k)
    change (widthScale n (s - e) * Real.sqrt (∑ i, (v (join (p, u)) i) ^ 2) <
      |initialLogit N ξ n (join (p, u))|) ↔ widthScale n (s - e) * A < |F u|
    rw [hlog, hv]
    simp only [join, initReadoutJoin, Training.ve, snocCol, Fin.snoc_last, A, F]
  have hT : MeasurableSet T := measurableSet_lt measurable_const continuous_abs.measurable
  have hF : Measurable F := by unfold F; fun_prop
  rw [hslice, ← Measure.map_apply hF hT]
  have hmap : γ.map F = ProbabilityTheory.gaussianReal 0
      (widthScale n s ^ 2 * ∑ i, a i ^ 2).toNNReal :=
    Limits.map_row_gaussian (widthScale n s) a
  rw [hmap, Limits.gaussianReal_eq_map_sqrt, Measure.map_apply (by fun_prop) hT]
  apply measure_mono
  intro g hg
  have hS : 0 ≤ ∑ i, a i ^ 2 := Finset.sum_nonneg fun _ _ => sq_nonneg _
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  have hs0 : 0 < widthScale n s := Real.rpow_pos_of_pos hn' _
  have hroot : (NNReal.sqrt (widthScale n s ^ 2 * ∑ i, a i ^ 2).toNNReal : ℝ) =
      widthScale n s * A := by
    rw [Real.coe_sqrt, Real.coe_toNNReal _ (mul_nonneg (sq_nonneg _) hS),
      Real.sqrt_mul (sq_nonneg _), Real.sqrt_sq hs0.le]
  have hscale : widthScale n (s - e) = widthScale n s * (n : ℝ) ^ e := by
    simp only [widthScale]
    rw [← Real.rpow_add hn']
    congr 1
    ring
  change widthScale n (s - e) * A < |(NNReal.sqrt
      (widthScale n s ^ 2 * ∑ i, a i ^ 2).toNNReal : ℝ) * g| at hg
  rw [hroot, abs_mul, abs_of_nonneg (mul_nonneg hs0.le (Real.sqrt_nonneg _)), hscale,
    mul_right_comm (widthScale n s) ((n : ℝ) ^ e) A] at hg
  exact lt_of_mul_lt_mul_left hg (mul_nonneg hs0.le (Real.sqrt_nonneg _))

/-- The untrained logit is a vanishing initial scalar on the open readout face [MP:382–384]. -/
theorem initial_zero (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (ξ : Input d) : AtLimit (initialLogit N ξ) 0 := by
  let s := N.param.initCost (Fin.last (k + 1))
  let e : ℝ := (s - 1 / 2) / 2
  have he : 0 < e := by dsimp [e, s]; linarith
  let Q : Statistic k d := fun n z => Training.gram
    ((initWeights N.param z).x N.act ξ (Fin.last k))
    ((initWeights N.param z).x N.act ξ (Fin.last k))
  let B (n : ℕ) : Set (Draw k d n) :=
    {z | widthScale n (s - e) *
      Real.sqrt (∑ i, ((initWeights N.param z).x N.act ξ (Fin.last k) i) ^ 2) <
      |initialLogit N ξ n z|}
  have hB : Rate.SummableRate (fun n => drawLaw k d n (B n)) :=
    Rate.rateIdeal_summableRate.mono_eventually (fun _ => prob_le_one)
      ((eventually_gt_atTop (0 : ℕ)).mono fun n hn => initReadout_tail N hφ ξ hn e)
      (gaussianPowerTail he)
  have ht := ProgramsAS.ae_eventually_of_summable hB (widthLaw k d)
    (fun n (z : Samples k d) => z n) (fun n => measurable_pi_apply n)
    (fun n => Measure.infinitePi_map_eval (drawLaw k d) n)
  obtain ⟨a, ha⟩ := initFeatureEnergy N hφ hi ξ
  have ha' : AtLimit Q a := ha
  unfold AtLimit at ha' ⊢
  filter_upwards [ht, ha'] with z hz hq
  have hscale : Tendsto (fun n => widthScale n e) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop he).comp tendsto_natCast_atTop_atTop
  have hbound : Tendsto (fun n => widthScale n e * Real.sqrt (Q n (z n))) atTop (𝓝 0) := by
    simpa only [zero_mul, Function.comp_def] using
      hscale.mul (Real.continuous_sqrt.continuousAt.tendsto.comp hq)
  apply tendsto_iff_norm_sub_tendsto_zero.2
  simp only [sub_zero, Real.norm_eq_abs]
  refine squeeze_zero' (Eventually.of_forall fun _ => abs_nonneg _) ?_ hbound
  filter_upwards [hz, eventually_gt_atTop (0 : ℕ)] with n hnot hn
  have hn' : (0 : ℝ) < n := by exact_mod_cast hn
  let v := (initWeights N.param (z n)).x N.act ξ (Fin.last k)
  have hsum : (n : ℝ) * Q n (z n) = ∑ i, v i ^ 2 := by
    change (n : ℝ) * ((∑ i, v i * v i) / n) = ∑ i, v i ^ 2
    simp only [pow_two]
    field_simp [ne_of_gt hn']
  have hw : widthScale n (s - e) * Real.sqrt n = widthScale n e := by
    simp only [widthScale, Real.sqrt_eq_rpow]
    rw [← Real.rpow_add hn']
    congr 1
    dsimp [e]
    ring
  change ¬ (widthScale n (s - e) * Real.sqrt (∑ i, v i ^ 2) <
    |initialLogit N ξ n (z n)|) at hnot
  apply (le_of_not_gt hnot).trans_eq
  rw [← hsum, Real.sqrt_mul hn'.le, ← mul_assoc, hw]

/-- Apply master_initial_ae to the actual Gaussian draw [TP4:1536–1549, MP:510–517]. -/
theorem represented_limit (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (s : Statistic k d) (he : Represented N s) :
    ∃ a, AtLimit s a := by
  classical
  obtain ⟨m, K, a, P, o, hP, hψ, ho, hread⟩ := he
  let c : Fin m → ℝ := fun j => match a j with
    | .scale e _ => if e = 0 then 1 else 0
    | .initial _ => 0
  let θ (n : ℕ) (z : Samples k d) (j : Fin m) := (a j).value N n (z n)
  have hj (j : Fin m) : ∀ᵐ z ∂widthLaw k d, Tendsto (fun n => θ n z j) atTop (𝓝 (c j)) := by
    cases ha : a j with
    | scale e he =>
      by_cases hz : e = 0
      · subst e
        simpa [θ, c, ha, Register.value, widthScale] using
          (ae_of_all (widthLaw k d) fun _ => (tendsto_const_nhds :
            Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1)))
      · have ht : Tendsto (fun n : ℕ => widthScale n e) atTop (𝓝 0) :=
          (tendsto_rpow_neg_atTop (lt_of_le_of_ne he (Ne.symm hz))).comp tendsto_natCast_atTop_atTop
        simpa only [θ, c, ha, Register.value, if_neg hz] using (ae_of_all (widthLaw k d) fun _ => ht)
    | initial ξ => simpa only [θ, c, ha, Register.value, AtLimit] using initial_zero N hφ hi hs ξ
  have hθ : ∀ᵐ z ∂widthLaw k d, Tendsto (fun n => θ n z) atTop (𝓝 c) :=
    (ae_all_iff.2 hj).mono fun _ h => tendsto_pi_nhds.2 h
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  refine ⟨P.limit 0 1 o c, ?_⟩
  filter_upwards [master_initial_ae P 0 1 (fun j _ => hP j) (fun j _ => hψ j)
    (widthLaw k d) (fun n z => z n) (widthLaw_gaussianDraws k d) θ c hθ o ho] with z hz
  exact hz.congr' ((eventually_gt_atTop (0 : ℕ)).mono fun n hn => (hread n hn (z n)).symm)

/-- Changing the exponent of one fresh weight matrix rescales its weighted sum. -/
private theorem init_sum_factor {n m : ℕ} (hn : 0 < n) (a b gain : ℝ) (w x : Fin m → ℝ) :
    (∑ i, (widthScale n a * w i) * x i) * gain =
      widthScale n (a - b) * ((∑ i, (widthScale n b * w i) * x i) * gain) := by
  rw [widthScale_factor hn a b]
  rw [← mul_assoc (widthScale n (a - b)) _ gain, Finset.mul_sum]
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- Matching earlier costs leaves just the current layer's relative width power. -/
private theorem init_pre_factor (p q : AbcParam (k + 1)) (φ : ℝ → ℝ) (ξ : Input d)
    {n : ℕ} (hn : 0 < n) (z : Draw k d n) (l : Layer k)
    (hp : ∀ j < l, p.initCost j.castSucc = q.initCost j.castSucc) (i : Fin n) :
    (initWeights p z).h φ ξ l i = widthScale n (p.initCost l.castSucc - q.initCost l.castSucc) *
      (initWeights q z).h φ ξ l i := by
  revert hp i
  induction l using Fin.induction with
  | zero =>
    intro _ i
    rw [weights_h_zero, weights_h_zero]
    simp only [Training.hid, Ops.linear_apply, initWeights]
    exact init_sum_factor hn _ _ _ _ _
  | succ j ih =>
    intro hp i
    have hj : j.castSucc < j.succ := Fin.castSucc_lt_succ
    have hprev (v : Fin n) : (initWeights p z).x φ ξ j.castSucc v =
        (initWeights q z).x φ ξ j.castSucc v := by
      have hh := ih (fun a ha => hp a (ha.trans hj)) v
      rw [hp j.castSucc hj, sub_self] at hh
      simpa only [Weights.x, widthScale, neg_zero, Real.rpow_zero, one_mul] using congrArg φ hh
    rw [weights_h_succ, weights_h_succ, funext hprev]
    simp only [Ops.linear_apply, initWeights]
    exact init_sum_factor hn _ _ _ _ _

/-- A matching body prefix gives the same feature for every draw. -/
private theorem init_vector_eq (p q : AbcParam (k + 1)) (φ : ℝ → ℝ) (ξ : Input d)
    {n : ℕ} (hn : 0 < n) (z : Draw k d n) (l : Layer k)
    (hp : ∀ j : Layer k, p.initCost j.castSucc = q.initCost j.castSucc) (kind : Feature) :
    vector ⟨p, φ⟩ kind (initWeights p z) l ξ = vector ⟨q, φ⟩ kind (initWeights q z) l ξ := by
  have hh (i : Fin n) := init_pre_factor p q φ ξ hn z l (fun j _ => hp j) i
  simp only [hp l, sub_self, widthScale, neg_zero, Real.rpow_zero, one_mul] at hh
  cases kind with
  | pre => exact funext hh
  | post => exact funext fun i => congrArg φ (hh i)

/-- A positive limiting coefficient detects a growing width power even in a one-sided bound. -/
private theorem bounded_widthScale_iff {u : ℕ → ℝ} {a e : ℝ} (ha : 0 < a)
    (hu : Tendsto u atTop (𝓝 a)) :
    (∃ B : ℝ, ∀ᶠ n in atTop, widthScale n e * u n ≤ B) ↔ 0 ≤ e := by
  constructor
  · rintro ⟨B, hB⟩
    by_contra! he
    have hinf : Tendsto (fun n : ℕ => widthScale n e) atTop atTop :=
      (tendsto_rpow_atTop (neg_pos.mpr he)).comp tendsto_natCast_atTop_atTop
    have hhalf : 0 < a / 2 := half_pos ha
    obtain ⟨n, hn, hb, hlow, hbig⟩ := ((eventually_gt_atTop (0 : ℕ)).and
      (hB.and ((hu.eventually (eventually_gt_nhds (half_lt_self ha))).and
        (hinf.eventually (eventually_gt_atTop (B / (a / 2))))))).exists
    have hscale : 0 < widthScale n e := Real.rpow_pos_of_pos (Nat.cast_pos.mpr hn) _
    exact ((div_lt_iff₀ hhalf).mp hbig).not_ge
      ((mul_le_mul_of_nonneg_left hlow.le hscale.le).trans hb)
  · intro he
    refine ⟨a + 1, ?_⟩
    filter_upwards [eventually_ge_atTop (1 : ℕ), hu.eventually_lt_const (lt_add_one a)] with n hn hu'
    have hs : widthScale n e ≤ 1 :=
      Real.rpow_le_one_of_one_le_of_nonpos (by exact_mod_cast hn) (neg_nonpos.mpr he)
    have hpos : 0 ≤ widthScale n e := Real.rpow_nonneg (Nat.cast_nonneg _) _
    calc
      widthScale n e * u n ≤ widthScale n e * (a + 1) := mul_le_mul_of_nonneg_left hu'.le hpos
      _ ≤ 1 * (a + 1) := mul_le_mul_of_nonneg_right hs (by linarith)
      _ = a + 1 := one_mul _

/-- A positive RMS limit gives deterministic constants for both eventual bounds. -/
private theorem exactOrder_of_pos_limit {s : Statistic k d} {a : ℝ} (ha : 0 < a)
    (h : AtLimit s a) : ExactOrder s := by
  unfold AtLimit at h
  have habs : ∀ᵐ z ∂widthLaw k d, Tendsto (fun n => |s n (z n)|) atTop (𝓝 a) :=
    h.mono fun _ hz => by simpa only [abs_of_pos ha] using hz.abs
  constructor
  · refine ⟨a + 1, by linarith, habs.mono fun z hz => ?_⟩
    simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using
      hz.eventually_le_const (lt_add_one a)
  · refine ⟨a / 2, half_pos ha, habs.mono fun z hz => ?_⟩
    simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using
      (hz.eventually (eventually_gt_nhds (half_lt_self ha))).mono fun _ hn => hn.le

/-- A preactivation of order one can carry no extra power relative to a positive RMS limit. -/
private theorem width_excess_zero {s t : Statistic k d} {a e : ℝ} (ha : 0 < a)
    (ht : AtLimit t a) (hs : ExactOrder s)
    (heq : ∀ n, 0 < n → ∀ z, s n z = widthScale n e * t n z) : e = 0 := by
  letI : IsProbabilityMeasure (widthLaw k d) := by
    unfold widthLaw
    infer_instance
  obtain ⟨⟨B, _, hB⟩, A, hA, hAev⟩ := hs
  unfold AtLimit at ht
  obtain ⟨z, hz, hu, hl⟩ := (ht.and (hB.and hAev)).exists
  simp only [widthScale, neg_zero, Real.rpow_zero, mul_one] at hu hl
  have hEq : (fun n => widthScale n e * t n (z n)) =ᶠ[atTop] (fun n => s n (z n)) :=
    (eventually_gt_atTop 0).mono fun n hn => (heq n hn (z n)).symm
  have he : 0 ≤ e := (bounded_widthScale_iff ha hz).1 ⟨B, by
    filter_upwards [hEq, hu] with n hn hB'
    rw [hn]
    exact (le_abs_self _).trans hB'⟩
  refine le_antisymm ?_ he
  by_contra! hpos
  have hscale : Tendsto (fun n : ℕ => widthScale n e) atTop (𝓝 0) :=
    (tendsto_rpow_neg_atTop hpos).comp tendsto_natCast_atTop_atTop
  have hzero : Tendsto (fun n => s n (z n)) atTop (𝓝 0) := by
    simpa only [zero_mul] using (hscale.mul hz).congr' hEq
  have habs : Tendsto (fun n => |s n (z n)|) atTop (𝓝 0) := by simpa only [abs_zero] using hzero.abs
  exact (not_lt_of_ge (le_of_tendsto_of_tendsto tendsto_const_nhds habs hl)) hA

/-- The kernel index for a postactivation energy is one beyond its preactivation. -/
private def initEnergyDepth (kind : Feature) (l : Layer k) : ℕ :=
  match kind with
  | .pre => l.val
  | .post => l.val + 1

/-- Insert the fixed-fan-in input matrix at the root of the nested square-matrix sample. -/
private def inputPrefix (d n : ℕ) : (j : ℕ) →
    (Fin n → Fin d → ℝ) × Limits.PSpace n j → Limits.Space d n (j + 1)
  | 0, p => ((), p.1)
  | j + 1, p => (inputPrefix d n j (p.1, p.2.1), p.2.2)

/-- The root insertion carries the product law to the MLP's recursive weight law. -/
private theorem inputPrefix_mp (d n : ℕ) (j : ℕ) : MeasurePreserving (inputPrefix d n j)
    ((Limits.weightLaw n d).prod (Limits.progLaw n j)) (Limits.law d n (j + 1)) := by
  induction j with
  | zero =>
    have he : inputPrefix d n 0 = Prod.swap := by
      funext ⟨E, u⟩
      cases u
      rfl
    rw [he]
    exact Measure.measurePreserving_swap
  | succ j ih =>
    have ha := (measurePreserving_prodAssoc (Limits.weightLaw n d) (Limits.progLaw n j)
      (Limits.weightLaw n n)).symm MeasurableEquiv.prodAssoc
    exact (ih.prod (MeasurePreserving.id (Limits.weightLaw n n))).comp ha

/-- Unpack the hidden matrices in execution order. -/
private def hiddenPrefix {k n : ℕ} (W : Idx k n → ℝ) : (j : ℕ) → Limits.PSpace n j
  | 0 => ()
  | j + 1 => (hiddenPrefix W j, if h : j < k then blk W ⟨j, h⟩ else 0)

/-- A prefix without repeated matrix indices has independent Gaussian matrix weights. -/
private theorem hiddenPrefix_mp (k n j : ℕ) (hj : j ≤ k) :
    MeasurePreserving (fun W : Idx k n → ℝ => hiddenPrefix W j) (matsLaw k n) (Limits.progLaw n j) := by
  cases k with
  | zero =>
    obtain rfl : j = 0 := Nat.eq_zero_of_le_zero hj
    exact ⟨measurable_const, by
      simp only [hiddenPrefix, Limits.progLaw]
      exact (Measure.map_const (matsLaw 0 n) ()).trans (by rw [measure_univ, one_smul]; rfl)⟩
  | succ k =>
    let m (r : ℕ) : Fin (k + 1) := if h : r < k + 1 then ⟨r, h⟩ else 0
    have hinj (s t : ℕ) (hst : s < t) (ht : t < j) : m s ≠ m t := by
      intro he
      have h := congrArg Fin.val he
      simp only [m, dif_pos (hst.trans (ht.trans_le hj)), dif_pos (ht.trans_le hj)] at h
      exact hst.ne h
    have he (W : Idx (k + 1) n → ℝ) (i : ℕ) (hi : i ≤ j) : hiddenPrefix W i = toPS m n i W := by
      induction i with
      | zero => rfl
      | succ i ih =>
        have hit : i < k + 1 := lt_of_lt_of_le (Nat.lt_of_succ_le hi) hj
        simp only [hiddenPrefix, toPS, m, dif_pos hit, ih (Nat.le_of_succ_le hi)]
        rfl
    rw [show (fun W : Idx (k + 1) n → ℝ => hiddenPrefix W j) = toPS m n j from
      funext fun W => he W j le_rfl]
    exact ⟨measurable_toPS m n j, matsLaw_map_toPS m n j hinj j le_rfl⟩

/-- The nested MLP samples the exact finite network prefix inside the packed draw. -/
private def initPrefix {k d n : ℕ} (j : ℕ) (z : Draw k d n) : Limits.Space d n (j + 1) :=
  inputPrefix d n j (initCol z.1, hiddenPrefix z.2 j)

/-- Discarding the readout column and the unused suffix leaves the Gaussian prefix law. -/
private theorem initPrefix_mp (k d n j : ℕ) (hj : j ≤ k) :
    MeasurePreserving (initPrefix (k := k) (d := d) (n := n) j) (drawLaw k d n)
      (Limits.law d n (j + 1)) := by
  have he : MeasurePreserving (initCol (n := n) (k := d))
      (Limits.weightLaw n (d + 1)) (Limits.weightLaw n d) :=
    ⟨measurable_initCol n d, weightLaw_map_initCol n d⟩
  exact (inputPrefix_mp d n j).comp (he.prod (hiddenPrefix_mp k n j hj))

/-- The executed preactivation agrees with the Gaussian MLP at every balanced layer. -/
private theorem initPrefix_pre (hi : N.param.InitStable) (ξ : Input d) {n : ℕ} (z : Draw k d n)
    (l : Layer k) : Limits.pre d n 1 N.act ξ l.val (initPrefix l.val z) =
      (initWeights N.param z).h N.act ξ l := by
  induction l using Fin.induction with
  | zero =>
    have hc : N.param.initCost 0 = 0 := by
      simpa [AbcParam.firstIndicator] using hi.1 (0 : Layer k)
    funext i
    simp only [Limits.pre, Limits.post, Limits.fanIn, initPrefix, inputPrefix, Fin.val_zero,
      weights_h_zero, Training.hid, initWeights, hc, widthScale, neg_zero, Real.rpow_zero, one_mul] <;> rfl
  | succ j ih =>
    have hc : N.param.initCost j.succ.castSucc = 1 / 2 := by
      simpa [AbcParam.firstIndicator] using hi.1 j.succ
    have hw : widthScale n (1 / 2) = 1 / Real.sqrt n := by
      rw [widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow]
      exact (one_div _).symm
    rw [weights_h_succ]
    change Ops.linear (1 / Real.sqrt n) (if h : j.val < k then blk z.2 ⟨j.val,h⟩ else 0)
      (fun i => N.act (Limits.pre d n 1 N.act ξ j.val (initPrefix j.val z) i)) =
      Ops.linear 1 ((initWeights N.param z).hidden j) ((initWeights N.param z).x N.act ξ j.castSucc)
    have ih' : Limits.pre d n 1 N.act ξ j.val (initPrefix j.val z) =
        (initWeights N.param z).h N.act ξ j.castSucc := ih
    rw [dif_pos j.isLt, ih']
    funext i
    simp only [Ops.linear_apply, initWeights, hc, hw, Weights.x, mul_one, Finset.sum_mul]
    exact Finset.sum_congr rfl fun _ _ => by ring

/-- The weak limit identifies the balanced energy with the scalar Gaussian kernel recursion. -/
private theorem standard_energy_cvp {φ : ℝ → ℝ} (hφ : Smooth φ) (ξ : Input d)
    (kind : Feature) (l : Layer k) :
    let M : Network k d := ⟨standard (k + 1) 1, φ⟩
    CvP (drawLaw k d) (fun _ z => Soundness.rms (vector M kind (initWeights M.param z) l ξ) ^ 2)
      (Limits.kernel 1 φ (Ops.meanSquare d ξ) (initEnergyDepth kind l)) := by
  let M : Network k d := ⟨standard (k + 1) 1, φ⟩
  have hi : M.param.InitStable := ((standard_stable_iff (L := k + 1) 1).2 le_rfl).1
  obtain ⟨C, p, hact⟩ := hφ.2 φ (by simp)
  have hmp (n : ℕ) := initPrefix_mp k d n l.val (Nat.le_of_lt_succ l.isLt)
  cases kind with
  | pre =>
    have hpre : CvP (fun n => Limits.law d n (l.val + 1))
        (fun n z => Ops.meanSquare n (Limits.pre d n 1 φ ξ l.val z))
        (Limits.kernel 1 φ (Ops.meanSquare d ξ) l.val) := fun ε hε =>
      Limits.mlp_second_moment d ξ 1 hφ.1.continuous (CLT.pseudoLipschitz_scalar_growth hact) l.val hε
    have hc := CvP.transport (fun n => (hmp n).measurable) (fun n => (hmp n).map_eq) hpre
    apply CvP.congr (h := hc)
    intro n z
    change Ops.meanSquare n (Limits.pre d n 1 φ ξ l.val (initPrefix l.val z)) = _
    rw [initPrefix_pre M hi ξ z l, Ops.meanSquare_eq, Soundness.rms_sq] <;> rfl
  | post =>
    have hc := CvP.transport (fun n => (hmp n).measurable) (fun n => (hmp n).map_eq)
      (Limits.post_meanSquare_tendsto d ξ 1 hφ.1.continuous
        (CLT.pseudoLipschitz_scalar_growth hact) (l.val + 1))
    have hq := Limits.kernel_eq_postKernel 1 φ (Ops.meanSquare d ξ) (l.val + 1)
    simp only [one_pow, one_mul] at hq
    rw [show initEnergyDepth .post l = l.val + 1 from rfl, hq]
    apply CvP.congr (h := hc)
    intro n z
    change Ops.meanSquare n (fun i => φ (Limits.pre d n 1 φ ξ l.val (initPrefix l.val z) i)) = _
    rw [initPrefix_pre M hi ξ z l, Ops.meanSquare_eq, Soundness.rms_sq] <;> rfl

section
open private rows_restrict from TensorEngine.Proofs.NoRank.Initial.Encoding

/-- The initial-row moment theorem controls the mean absolute error of each untrained PL energy. -/
private theorem initTestMean (hφ : Smooth N.act) (hi : N.param.InitStable) (ξ : Input d)
    (l : Layer k) (g : ℝ → ℝ) (hg : GenX.Plx (fun u : Fin 1 → ℝ => g (u 0))) :
    let Q : Statistic k d := fun n z => (∑ i, g ((initWeights N.param z).h N.act ξ l i) ^ 2) / n
    ∃ b, (∀ n, Measurable (Q n)) ∧ (∀ n, Integrable (Q n) (drawLaw k d n)) ∧
      Tendsto (fun n => ∫ z, |Q n z - b| ∂drawLaw k d n) atTop (𝓝 0) := by
  let P := initProgram N ξ
  let c : Fin 0 → ℝ := Fin.elim0
  let Φ := fixed P.input c
  let Ψ := fixed P.ψ c
  have hΦ : IV.JointPLV Φ := by
    intro j
    by_cases hj : j < k
    · obtain ⟨C, p, hact⟩ := hφ.2 N.act (by simp)
      simpa only [Φ, fixed, P, Program.input, initProgram, dif_pos hj] using
        (initTest_pl ξ j j N.act (LocPL.of_pl hact)).pl
    · simpa only [Φ, fixed, P, Program.input, initProgram, dif_neg hj] using
        (show GenX.Plx (fun _ : Fin (j + (d + 1 + j)) → ℝ => 0) from GenX.plx_const 0).pl
  have hΨ : IV.JointPLV Ψ := fun j => (show GenX.Plx (fun _ : Fin (j + (d + 1 + j)) → ℝ => 0) from GenX.plx_const 0).pl
  let D := ProgramsModes.initialRowModel P.matIndex P.tr P.σ Φ Ψ 0 1 l.val
  let f (u : Fin (l.val + (d + 1 + l.val)) → ℝ) :=
    g (initPreRow ξ l.val (fun i => u (Fin.natAdd l.val i))) ^ 2
  obtain ⟨Cg, pg, hg'⟩ := hg.pl
  have hf : GenX.Plx f := GenX.plx_sq (initTest_pl ξ l.val l.val g hg)
  obtain ⟨Cf, pf, htest⟩ := hf.pl
  let Q : Statistic k d := fun n z => (∑ i, g ((initWeights N.param z).h N.act ξ l i) ^ 2) / n
  let drop (n : ℕ) := Prod.map (id : (Fin n → Fin (d + 1) → ℝ) → _) (IV.restr (M := k) (d := 1) (n := n))
  have hmp (n : ℕ) : MeasurePreserving (drop n) (D.law n) (drawLaw k d n) := by
    have hr : Measurable (IV.restr (M := k) (d := 1) (n := n)) :=
      measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castAdd 1 i.1, i.2)
    refine ⟨measurable_id.prodMap hr, (ivLaw_dropMatrix (M := k) (0 : Fin (d + 1) → ℝ) 1 n).trans ?_⟩
    have h := (widthLaw_gaussianDraws k d).law n
    rw [show widthLaw k d = Measure.infinitePi (drawLaw k d) from rfl, Measure.infinitePi_map_eval] at h
    exact h.symm
  have he (n : ℕ) (z : Programs.NoRank.Initial.Draw (k + 1) (d + 1) n) :
      D.average f n z = Q n (drop n z) := by
    change (∑ i, f (D.row n z i)) / n = (∑ i, g ((initWeights N.param (drop n z)).h N.act ξ l i) ^ 2) / n
    congr 1
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [D, ProgramsModes.initialRowModel, f, Fin.append_right, Φ, Ψ]
    rw [rows_restrict P c z.1 z.2 l.val]
    exact congrArg (fun x => g x ^ 2) (initProgram_pre N hi ξ (drop n z) l i)
  have hm (n : ℕ) : Measurable (Q n) := by
    have hc := CLT.pseudoLipschitz_scalar_continuous hg'
    exact (Finset.measurable_sum _ fun i _ => ((hc.comp (continuous_initPre N hφ ξ n l i)).pow 2).measurable).div_const _
  have hint (n : ℕ) : Integrable (Q n) (drawLaw k d n) := by
    apply ((hmp n).integrable_comp (hm n).aestronglyMeasurable).1
    have hv (i : Fin n) : Integrable (fun z => f (D.row n z i)) (D.law n) :=
      ProgramsModes.initialRows_integrable P.matIndex P.tr P.σ 0 1 l.val hΦ hΨ f Cf pf htest n i
    have hav : Integrable (D.average f n) (D.law n) := (integrable_finsetSum _ fun i _ => hv i).div_const _
    rw [show Q n ∘ drop n = D.average f n from funext fun z => (he n z).symm]
    exact hav
  refine ⟨D.expectation f, hm, hint, ?_⟩
  have hpow : ProgramsModes.MeanPower D.law (D.average f) (D.expectation f) 1 :=
    ProgramsModes.initialAverage_powerMeans P.matIndex P.tr P.σ 0 1 l.val hΦ hΨ f Cf pf htest 1 le_rfl
  apply hpow.2.congr
  intro n
  simp only [pow_one, he]
  rw [← (hmp n).map_eq]
  exact (integral_map (hmp n).measurable.aemeasurable
    ((hm n).sub_const (D.expectation f)).abs.aestronglyMeasurable).symm
end

/-- Mean convergence of a balanced Gaussian hidden energy on the initialization product. -/
private theorem standard_energy_L1 {φ : ℝ → ℝ} (hφ : Smooth φ) (ξ : Input d)
    (kind : Feature) (l : Layer k) :
    let M : Network k d := ⟨standard (k + 1) 1, φ⟩
    let Q : Statistic k d := fun _ z => Soundness.rms (vector M kind (initWeights M.param z) l ξ) ^ 2
    let q := Limits.kernel 1 φ (Ops.meanSquare d ξ) (initEnergyDepth kind l)
    (∀ᶠ n in atTop, Integrable (Q n) (drawLaw k d n)) ∧
      Tendsto (fun n => eLpNorm ((fun z : Samples k d => Q n (z n)) - fun _ => q) 1
        (widthLaw k d)) atTop (𝓝 0) := by
  let M : Network k d := ⟨standard (k + 1) 1, φ⟩
  let Q : Statistic k d := fun _ z => Soundness.rms (vector M kind (initWeights M.param z) l ξ) ^ 2
  let q := Limits.kernel 1 φ (Ops.meanSquare d ξ) (initEnergyDepth kind l)
  have hi : M.param.InitStable := ((standard_stable_iff (L := k + 1) 1).2 le_rfl).1
  obtain ⟨b, hm, hI, hb⟩ : ∃ b : ℝ, (∀ n, Measurable (Q n)) ∧ (∀ n, Integrable (Q n) (drawLaw k d n)) ∧
      Tendsto (fun n => ∫ z, |Q n z - b| ∂drawLaw k d n) atTop (𝓝 0) := by
    cases kind with
    | pre =>
      simpa only [Q, vector, Soundness.rms_sq, id_eq] using
        initTestMean M hφ hi ξ l id (GenX.plx_coord (0 : Fin 1))
    | post =>
      obtain ⟨_, _, hact⟩ := hφ.2 φ (by simp)
      simpa only [Q, vector, Soundness.rms_sq, Weights.x] using
        initTestMean M hφ hi ξ l φ (LocPL.of_pl hact)
  let ν := widthLaw k d
  letI : IsProbabilityMeasure ν := by
    unfold ν widthLaw
    infer_instance
  let F (n : ℕ) (z : Samples k d) := Q n (z n)
  have hnorm (n : ℕ) :
      eLpNorm (F n - fun _ => b) 1 ν = ENNReal.ofReal (∫ z, |Q n z - b| ∂drawLaw k d n) := by
    have he : MeasurePreserving (fun z : Samples k d => z n) ν (drawLaw k d n) :=
      measurePreserving_eval_infinitePi (drawLaw k d) n
    have hmeas := ((hm n).sub_const b).aestronglyMeasurable (μ := drawLaw k d n)
    change eLpNorm ((fun u => Q n u - b) ∘ (fun z : Samples k d => z n)) 1 ν = _
    rw [eLpNorm_comp_measurePreserving hmeas he, eLpNorm_one_eq_lintegral_enorm hmeas]
    simpa only [Real.norm_eq_abs, Pi.sub_apply] using
      (ofReal_integral_norm_eq_lintegral_enorm ((hI n).sub (integrable_const b))).symm
  have hb' : Tendsto (fun n => eLpNorm (F n - fun _ => b) 1 ν) atTop (𝓝 0) := by
    simpa only [hnorm, ENNReal.ofReal_zero] using
      (show Tendsto (fun n => ENNReal.ofReal (∫ z, |Q n z - b| ∂drawLaw k d n)) atTop
        (𝓝 (ENNReal.ofReal 0)) from ENNReal.tendsto_ofReal hb)
  have hq' : TendstoInMeasure ν F atTop (fun _ => q) :=
    CLT.infinitePi_lift_cvp (μ := drawLaw k d) (hXm := hm) (hX := standard_energy_cvp hφ ξ kind l)
  obtain ⟨_, heq⟩ := (tendstoInMeasure_ae_unique
    (tendstoInMeasure_of_tendsto_eLpNorm (p := 1) one_ne_zero hb') hq').exists
  have hbq : b = q := heq
  exact ⟨Eventually.of_forall hI, by
    change Tendsto (fun n => eLpNorm (F n - fun _ => q) 1 ν) atTop (𝓝 0)
    rw [← hbq]
    exact hb'⟩

/-- The positive Gaussian RMS limit also identifies the limiting second moment. -/
private theorem standard_init_rms {φ : ℝ → ℝ} (hφ : Smooth φ) (hne : ∃ x, φ x ≠ 0)
    (ξ : Input d) (hx : ξ ≠ 0) (kind : Feature) (l : Layer k) :
    let M : Network k d := ⟨standard (k + 1) 1, φ⟩
    let R : Statistic k d := fun _ z => Soundness.rms (vector M kind (initWeights M.param z) l ξ)
    ∃ a : ℝ, 0 < a ∧ AtLimit R a ∧
      (∀ᶠ n in atTop, Integrable (fun z => R n z ^ 2) (drawLaw k d n)) ∧
      Tendsto (fun n => ∫ z, R n z ^ 2 ∂drawLaw k d n) atTop (𝓝 (a ^ 2)) := by
  let M : Network k d := ⟨standard (k + 1) 1, φ⟩
  let R : Statistic k d := fun _ z => Soundness.rms (vector M kind (initWeights M.param z) l ξ)
  let Q (n : ℕ) (z : Samples k d) := R n (z n) ^ 2
  let q := Limits.kernel 1 φ (Ops.meanSquare d ξ) (initEnergyDepth kind l)
  let ν := widthLaw k d
  letI : IsProbabilityMeasure ν := by
    unfold ν widthLaw
    infer_instance
  have heval (n : ℕ) : MeasurePreserving (fun z : Samples k d => z n) ν (drawLaw k d n) :=
    measurePreserving_eval_infinitePi (drawLaw k d) n
  obtain ⟨C, p, hact⟩ := hφ.2 φ (by simp)
  have hi : M.param.InitStable := ((standard_stable_iff (L := k + 1) 1).2 le_rfl).1
  have hpos : 0 < Ops.meanSquare d ξ := by
    obtain ⟨i, hi'⟩ : ∃ i : Fin d, ξ i ≠ 0 := by
      by_contra! hall
      exact hx (funext hall)
    rw [Ops.meanSquare_eq]
    exact div_pos (Finset.sum_pos' (fun j _ => sq_nonneg (ξ j))
      ⟨i, Finset.mem_univ i, sq_pos_of_ne_zero hi'⟩) (Nat.cast_pos.mpr (Nat.zero_lt_of_lt i.isLt))
  have hq : 0 < q := Limits.kernel_pos hφ.1.continuous (CLT.pseudoLipschitz_scalar_growth hact)
    hne one_ne_zero hpos _
  have hpath : ∃ b, ∀ᵐ z ∂ν, Tendsto (fun n => Q n z) atTop (𝓝 b) := by
    cases kind with
    | pre =>
      simpa only [Q, R, ν, vector, Soundness.rms_sq, AtLimit, id_eq] using
        initTestEnergy M hφ hi ξ l id (GenX.plx_coord (0 : Fin 1))
    | post =>
      simpa only [Q, R, ν, vector, Weights.x, Soundness.rms_sq, AtLimit] using
        initTestEnergy M hφ hi ξ l φ (LocPL.of_pl hact)
  obtain ⟨b, hb⟩ := hpath
  obtain ⟨hint, hL⟩ := standard_energy_L1 (k := k) hφ ξ kind l
  have hL' : Tendsto (fun n => eLpNorm (Q n - fun _ => q) 1 ν) atTop (𝓝 0) := hL
  have hprob : TendstoInMeasure ν Q atTop (fun _ => q) :=
    tendstoInMeasure_of_tendsto_eLpNorm one_ne_zero hL'
  obtain ⟨ns, hns, hsub⟩ := hprob.exists_seq_tendsto_ae'
  obtain ⟨z, hz, hz'⟩ := (hb.and hsub).exists
  have hbq : b = q := tendsto_nhds_unique (hz.comp hns) hz'
  have hp : ∀ᶠ n in atTop, Integrable (Q n) ν :=
    hint.mono fun n hn => ((heval n).integrable_comp hn.aestronglyMeasurable).2 hn
  have hm : Tendsto (fun n => ∫ z, Q n z ∂ν) atTop (𝓝 q) := by
    simpa using tendsto_integral_of_L1' (fun _ : Samples k d => q) hp hL'
  refine ⟨Real.sqrt q, Real.sqrt_pos.mpr hq, ?_, hint, ?_⟩
  · filter_upwards [hb] with z hz
    rw [hbq] at hz
    apply (Real.continuous_sqrt.continuousAt.tendsto.comp hz).congr
    intro n
    exact Real.sqrt_sq (Soundness.rms_nonneg _)
  · rw [Real.sq_sqrt hq.le]
    refine hm.congr' (hint.mono fun n hn => ?_)
    change (∫ z : Samples k d, R n (z n) ^ 2 ∂ν) = ∫ z, R n z ^ 2 ∂drawLaw k d n
    rw [← (heval n).map_eq] at hn ⊢
    exact (integral_map (heval n).measurable.aemeasurable hn.aestronglyMeasurable).symm

/-- Integrating out the independent readout leaves exactly its width power times the body energy. -/
private theorem initReadout_square (hφ : Smooth N.act) (ξ : Input d) {n : ℕ} (hn : 0 < n)
    (hQ : Integrable (fun z : Draw k d n =>
      Soundness.rms ((initWeights N.param z).x N.act ξ (Fin.last k)) ^ 2) (drawLaw k d n)) :
    Integrable (fun z => (initialLogit N ξ n z) ^ 2) (drawLaw k d n) ∧
    (∫ z, (initialLogit N ξ n z) ^ 2 ∂drawLaw k d n) =
      widthScale n (2 * N.param.initCost (Fin.last _) - 1) *
        ∫ z, Soundness.rms ((initWeights N.param z).x N.act ξ (Fin.last k)) ^ 2 ∂drawLaw k d n := by
  let μ := (Limits.weightLaw n d).prod (matsLaw k n)
  let γ := stdPi n
  let s := N.param.initCost (Fin.last (k + 1))
  let v (z : Draw k d n) := (initWeights N.param z).x N.act ξ (Fin.last k)
  let Q (z : Draw k d n) := Soundness.rms (v z) ^ 2
  let a (p : (Fin n → Fin d → ℝ) × (Idx k n → ℝ)) := v (snocCol (p.1, fun _ => 0), p.2)
  let A (p : (Fin n → Fin d → ℝ) × (Idx k n → ℝ)) := Soundness.rms (a p) ^ 2
  let F (p : ((Fin n → Fin d → ℝ) × (Idx k n → ℝ)) × (Fin n → ℝ)) :=
    (∑ i, p.2 i * a p.1 i) * widthScale n s
  have hjoin := initReadoutJoin_mp k d n
  have hv (p) (u : Fin n → ℝ) : v (initReadoutJoin (p, u)) = a p :=
    congrFun (initFeature_snoc N ξ p.1 u p.2) (Fin.last k)
  have hQm : Measurable Q := by
    simp only [Q, Soundness.rms_sq]
    exact (Finset.measurable_sum _ fun i _ =>
      (continuous_initFeature N hφ ξ n (Fin.last k) i).measurable.pow_const 2).div_const _
  have hAm : Measurable A :=
    hQm.comp ((measurable_snocCol n d |>.comp (measurable_fst.prodMk measurable_const)).prodMk measurable_snd)
  have hlog (z : Draw k d n) : initialLogit N ξ n z =
      (∑ i, Training.ve z.1 i * v z i) * widthScale n s := by
    simp only [initialLogit, Weights.f, Ops.linear_apply, mul_one]
    change (∑ i, (widthScale n s * Training.ve z.1 i) * v z i) = _
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl fun _ _ => by ring
  have hlogm : Measurable (fun z => (initialLogit N ξ n z) ^ 2) := by
    simp_rw [hlog]
    apply Measurable.pow_const
    refine (Finset.measurable_sum _ fun i _ => Measurable.mul ?_
      (continuous_initFeature N hφ ξ n (Fin.last k) i).measurable).mul_const _
    unfold Training.ve
    fun_prop
  have hF (p) : initialLogit N ξ n (initReadoutJoin p) = F p := by
    rw [hlog, hv p.1 p.2]
    simp only [initReadoutJoin, Training.ve, snocCol, Fin.snoc_last, F]
  have hQE (p) : Q (initReadoutJoin p) = A p.1 := congrArg (fun x => Soundness.rms x ^ 2) (hv p.1 p.2)
  have hfst : MeasurePreserving Prod.fst (μ.prod γ) μ := measurePreserving_fst
  have hAi : Integrable A μ := by
    apply (hfst.integrable_comp hAm.aestronglyMeasurable).1
    simpa only [Function.comp_def, hQE] using (hjoin.integrable_comp hQm.aestronglyMeasurable).2 hQ
  have hslice (p) : Integrable (fun u => F (p, u) ^ 2) γ ∧
      (∫ u, F (p, u) ^ 2 ∂γ) = widthScale n (2 * s - 1) * A p := by
    let b := widthScale n s ^ 2 * ∑ i, a p i ^ 2
    have hmap : MeasurePreserving (fun u => F (p, u)) γ (ProbabilityTheory.gaussianReal 0 b.toNNReal) :=
      ⟨by
        dsimp [F]
        fun_prop, Limits.map_row_gaussian (widthScale n s) (a p)⟩
    have hm : Measurable (fun x : ℝ => x ^ 2) := measurable_id.pow_const 2
    refine ⟨(hmap.integrable_comp hm.aestronglyMeasurable).2
      (ProbabilityTheory.memLp_id_gaussianReal (μ := 0) (v := b.toNNReal) 2).integrable_sq, ?_⟩
    calc
      _ = Limits.gaussAvg (fun x => x ^ 2) b.toNNReal := by
        rw [Limits.gaussAvg, ← hmap.map_eq, integral_map hmap.measurable.aemeasurable hm.aestronglyMeasurable]
      _ = b := (Limits.gaussAvg_sq _).trans (Real.coe_toNNReal _ (by
        dsimp [b]
        positivity))
      _ = _ := by
        simp only [A, Soundness.rms_sq, widthScale_mean hn]
        simp only [b, two_mul, widthScale_add hn, pow_two]
  have hmean (p) : (∫ u, F (p, u) ^ 2 ∂γ) = widthScale n (2 * s - 1) * A p := (hslice p).2
  have hFm : Measurable (fun p => F p ^ 2) := by
    simpa only [Function.comp_def, hF] using hlogm.comp hjoin.measurable
  have hiF : Integrable (fun p => F p ^ 2) (μ.prod γ) := by
    apply (integrable_prod_iff hFm.aestronglyMeasurable).2
    refine ⟨ae_of_all _ fun p => (hslice p).1, ?_⟩
    simp only [Real.norm_eq_abs, abs_sq, hmean]
    exact hAi.const_mul _
  refine ⟨(hjoin.integrable_comp hlogm.aestronglyMeasurable).1 (by
    simpa only [Function.comp_def, hF] using hiF), ?_⟩
  change (∫ z, (initialLogit N ξ n z) ^ 2 ∂drawLaw k d n) = _ * ∫ z, Q z ∂drawLaw k d n
  rw [← hjoin.map_eq, integral_map hjoin.measurable.aemeasurable hlogm.aestronglyMeasurable,
    integral_map hjoin.measurable.aemeasurable hQm.aestronglyMeasurable]
  simp only [hF, hQE]
  rw [integral_prod _ hiF]
  simp only [hmean, integral_const_mul]
  congr 1
  rw [← integral_map hfst.measurable.aemeasurable hAm.aestronglyMeasurable, hfst.map_eq]

/-- Once the body powers match, only the readout power affects its second-moment bound. -/
private theorem initReadout_bound_iff (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0)
    (ξ : Input d) (hx : ξ ≠ 0)
    (hc : ∀ j : Layer k, N.param.initCost j.castSucc = (standard (k + 1) 1).initCost j.castSucc) :
    (∃ B : ℝ, ∀ᶠ n in atTop,
      Integrable (fun z => (initialLogit N ξ n z) ^ 2) (drawLaw k d n) ∧
      (∫ z, (initialLogit N ξ n z) ^ 2 ∂drawLaw k d n) ≤ B) ↔
      1 / 2 ≤ N.param.initCost (Fin.last _) := by
  let q := standard (k + 1) 1
  let R (n : ℕ) (z : Draw k d n) := Soundness.rms ((initWeights q z).x N.act ξ (Fin.last k))
  obtain ⟨a, ha, _, hint, hmean⟩ := standard_init_rms (k := k) hφ hne ξ hx .post (Fin.last k)
  let s := N.param.initCost (Fin.last (k + 1))
  have hid : ∀ᶠ n in atTop,
      Integrable (fun z => (initialLogit N ξ n z) ^ 2) (drawLaw k d n) ∧
      (∫ z, (initialLogit N ξ n z) ^ 2 ∂drawLaw k d n) =
        widthScale n (2 * s - 1) * ∫ z, R n z ^ 2 ∂drawLaw k d n := by
    filter_upwards [hint, eventually_gt_atTop (0 : ℕ)] with n hi hn
    have he (z : Draw k d n) :
        (initWeights N.param z).x N.act ξ (Fin.last k) = (initWeights q z).x N.act ξ (Fin.last k) :=
      init_vector_eq N.param q N.act ξ hn z (Fin.last k) hc .post
    have hi' : Integrable (fun z : Draw k d n =>
        Soundness.rms ((initWeights N.param z).x N.act ξ (Fin.last k)) ^ 2) (drawLaw k d n) := by
      simp only [he]
      exact hi
    simpa only [he, R, s] using initReadout_square N hφ ξ hn hi'
  have hpow := bounded_widthScale_iff (e := 2 * s - 1) (sq_pos_of_pos ha) hmean
  constructor
  · rintro ⟨B, hB⟩
    have h := hpow.1 ⟨B, by
      filter_upwards [hB, hid] with n hb h
      exact h.2.ge.trans hb.2⟩
    change 1 / 2 ≤ s
    linarith
  · intro hs
    change 1 / 2 ≤ s at hs
    obtain ⟨B, hB⟩ := hpow.2 (by linarith)
    exact ⟨B, (hid.and hB).mono fun n h => ⟨h.1.1, h.1.2.le.trans h.2⟩⟩

/-- thm:initstable [MP:251–282], retaining the expectation in eq:initstable. -/
theorem initial_iff [NeZero d] (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0) :
    InitialStable N ↔ N.param.InitStable := by
  let q := standard (k + 1) 1
  have hq : q.InitStable := ((standard_stable_iff (L := k + 1) 1).2 le_rfl).1
  constructor
  · intro hs
    let ξ : Input d := fun _ => 1
    have hx : ξ ≠ 0 := fun h => one_ne_zero (congrFun h (0 : Fin d))
    obtain ⟨ho, hread⟩ := hs ξ hx
    have hc (l : Layer k) : N.param.initCost l.castSucc = q.initCost l.castSucc := by
      induction l using WellFoundedLT.induction with
      | _ l ih =>
        obtain ⟨a, ha, hlim, _, _⟩ := standard_init_rms (k := k) hφ hne ξ hx .pre l
        have he := width_excess_zero ha hlim (ho .pre l) (e := N.param.initCost l.castSucc - q.initCost l.castSucc)
          (fun n hn z => by
            change Soundness.rms ((initWeights N.param z).h N.act ξ l) = _ * Soundness.rms ((initWeights q z).h N.act ξ l)
            rw [funext (init_pre_factor N.param q N.act ξ hn z l ih), Soundness.rms_smul,
              abs_of_pos (show 0 < widthScale n _ from Real.rpow_pos_of_pos (Nat.cast_pos.mpr hn) _)])
        exact sub_eq_zero.mp he
    exact ⟨fun l => (hc l).trans (hq.1 l), (initReadout_bound_iff N hφ hne ξ hx hc).1 hread⟩
  · intro hi ξ hx
    have hc (l : Layer k) : N.param.initCost l.castSucc = q.initCost l.castSucc :=
      (hi.1 l).trans (hq.1 l).symm
    refine ⟨?_, (initReadout_bound_iff N hφ hne ξ hx hc).2 hi.2⟩
    intro kind l
    obtain ⟨a, ha, hlim, _, _⟩ := standard_init_rms (k := k) hφ hne ξ hx kind l
    apply exactOrder_of_pos_limit ha
    filter_upwards [hlim] with z hz
    apply hz.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact congrArg Soundness.rms (init_vector_eq N.param q N.act ξ hn (z n) l hc kind).symm


/-- Use a row-Gram readout for an equal statistic at every positive width. -/
private theorem represented_of_gram {v w : Rows k d} {s : Statistic k d}
    (hv : EncodedRows N v) (hw : EncodedRows N w)
    (h : ∀ n, 0 < n → ∀ z, s n z = Training.gram (v n z) (w n z)) : Represented N s := by
  obtain ⟨m, K, a, P, o, hP, hψ, ho, he⟩ := encode_row_gram N v w hv hw
  exact ⟨m, K, a, P, o, hP, hψ, ho, fun n hn z => (h n hn z).trans (he n hn z)⟩

/-- Squared normalized lifetime (pre)feature displacement, eq:Zzt [MP:415–509, 612–618]. -/
theorem encode_hidden_change (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d)
    (t : ℕ) (kind : Feature) (l : Layer k) (ξ : Input d) :
    Represented N (normalized (fun _ z => (Soundness.rms (change N kind u t l ξ z)) ^ 2)
      (2 * prefixRate N.param l)) := by
  have h := (encode_stage N hφ hp u t).1.changeRow kind l ξ
  apply represented_of_gram N h h
  intro n hn z
  let v := change N kind u t l ξ z
  let e := prefixRate N.param l
  change Soundness.rms v ^ 2 / widthScale n (2 * e) =
    Training.gram (fun i => v i / widthScale n e) (fun i => v i / widthScale n e)
  rw [Soundness.rms_sq, two_mul, widthScale_add hn, Training.gram]
  simp only [div_eq_mul_inv, Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro i _
  field_simp [widthScale_ne hn e, (Nat.cast_pos.mpr hn : 0 < (n : ℝ)).ne'] <;> ring

/-- The two empirical readouts in eq:delflimit after their separate width scalings [MP:498–509, 593–604]. -/
theorem encode_readout_terms (hφ : Smooth N.act) (hp : N.param.Pseudostable) (u : Routine d)
    (t : ℕ) (ξ : Input d) :
    Represented N (normalized (fun _ z =>
      readoutUpdate (initWeights N.param z) (state N u t z) N.act ξ) (N.param.stepCost (Fin.last _) - 1)) ∧
    Represented N (normalized (fun _ z =>
      readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ)
      (N.param.initCost (Fin.last _) + N.param.r - 1)) := by
  have ht := (encode_stage N hφ hp u t).1
  let l := Fin.last k
  have hl : prefixRate N.param l = N.param.r := by simp [l, prefixRate, AbcParam.r, Fin.le_last]
  constructor
  · apply represented_of_gram N ht.readout (ht.feature l ξ)
    intro n hn z
    have h := (scaled_readout_grams hn N.param z (state N u t z) N.act ξ N.param.r).1
    exact (div_eq_iff (widthScale_ne hn _)).2 (h.symm.trans (mul_comm _ _))
  · apply represented_of_gram N (encoded_readout_column N) (ht.changeRow .post l ξ)
    intro n hn z
    change readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ /
      widthScale n (N.param.initCost (Fin.last _) + N.param.r - 1) =
      Training.gram (Training.ve z.1) (fun i => change N .post u t l ξ z i / widthScale n (prefixRate N.param l))
    rw [hl]
    have h := (scaled_readout_grams hn N.param z (state N u t z) N.act ξ N.param.r).2
    exact (div_eq_iff (widthScale_ne hn _)).2 (h.symm.trans (mul_comm _ _))

/-- Restore a nonincreasing width power after taking the encoded limit. -/
private theorem atLimit_unscale {s : Statistic k d} {e a : ℝ} (he : 0 ≤ e)
    (h : AtLimit (normalized s e) a) : AtLimit s (if e = 0 then a else 0) := by
  by_cases he0 : e = 0
  · subst e
    unfold AtLimit at h ⊢
    simpa only [eq_self, ↓reduceIte, normalized, widthScale, neg_zero, Real.rpow_zero,
      div_one] using h
  · rw [if_neg he0]
    have hscale : Tendsto (fun n : ℕ => widthScale n e) atTop (𝓝 0) :=
      (tendsto_rpow_neg_atTop (lt_of_le_of_ne he (Ne.symm he0))).comp
        tendsto_natCast_atTop_atTop
    unfold AtLimit at h ⊢
    filter_upwards [h] with z hz
    have hproduct : Tendsto (fun n => normalized s e n (z n) * widthScale n e) atTop (𝓝 0) := by
      simpa only [mul_zero] using hz.mul hscale
    apply hproduct.congr'
    filter_upwards [eventually_gt_atTop (0 : ℕ)] with n hn
    exact div_mul_cancel₀ _
      (Real.rpow_pos_of_pos (Nat.cast_pos.mpr hn) (-e)).ne'

/-- Take the root of a converging squared RMS. -/
private theorem atLimit_rms {v : Rows k d} {a : ℝ}
    (h : AtLimit (fun n z => Soundness.rms (v n z) ^ 2) a) :
    AtLimit (fun n z => Soundness.rms (v n z)) (Real.sqrt a) := by
  unfold AtLimit at h ⊢
  filter_upwards [h] with z hz
  apply (Real.continuous_sqrt.continuousAt.tendsto.comp hz).congr
  intro n
  exact Real.sqrt_sq (Soundness.rms_nonneg _)

/-- The limit supplies a deterministic bound shared by all sufficiently large widths. -/
private theorem upper_of_atLimit {s : Statistic k d} {a : ℝ} (h : AtLimit s a) : Upper s := by
  refine ⟨|a| + 1, by positivity, ?_⟩
  unfold AtLimit at h
  filter_upwards [h] with z hz
  have habs : Tendsto (fun n => |s n (z n)|) atTop (𝓝 |a|) :=
    continuous_abs.continuousAt.tendsto.comp hz
  simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using
    (habs.eventually_lt_const (lt_add_of_pos_right _ zero_lt_one)).mono fun _ hn => hn.le

/-- The two lifetime readout terms retain their limits precisely on their respective facets. -/
private theorem atLimit_logit_change (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (u : Routine d) (t : ℕ) (ξ : Input d) :
    ∃ a b, AtLimit (fun n z => logits N u t ξ n z - initialLogit N ξ n z)
      ((if N.param.stepCost (Fin.last _) - 1 = 0 then a else 0) +
        (if N.param.initCost (Fin.last _) + N.param.r - 1 = 0 then b else 0)) := by
  obtain ⟨hupdate, hfeature⟩ := encode_readout_terms N hφ hp u t ξ
  obtain ⟨a, ha⟩ := represented_limit N hφ hp.1 hs _ hupdate
  obtain ⟨b, hb⟩ := represented_limit N hφ hp.1 hs _ hfeature
  have ha' := atLimit_unscale (sub_nonneg.mpr hp.2.2.1) ha
  have hb' := atLimit_unscale (sub_nonneg.mpr hp.2.2.2) hb
  refine ⟨a, b, ?_⟩
  unfold AtLimit at ha' hb' ⊢
  filter_upwards [ha', hb'] with z hza hzb
  simpa only [logits, initialLogit, logit_change] using hza.add hzb

theorem executed_bounds (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hs : 1/2 < N.param.initCost (Fin.last _))
    (u : Routine d) (t : ℕ) (ξ : Input d) :
    (∀ kind l, Upper (fun _ z => Soundness.rms (change N kind u t l ξ z))) ∧
      Upper (logits N u t ξ) := by
  constructor
  · intro kind l
    have hbody : 0 ≤ N.param.r := hp.2.1
    rw [AbcParam.r, Finset.le_inf'_iff] at hbody
    have hprefix : 0 ≤ prefixRate N.param l := by
      exact (Finset.le_inf'_iff _ _).2 fun j _ => hbody j (Finset.mem_univ j)
    obtain ⟨a, ha⟩ := represented_limit N hφ hp.1 hs _ (encode_hidden_change N hφ hp u t kind l ξ)
    exact upper_of_atLimit (atLimit_rms (atLimit_unscale
      (mul_nonneg (by norm_num : (0 : ℝ) ≤ 2) hprefix) ha))
  · obtain ⟨a, b, hchange⟩ := atLimit_logit_change N hφ hp hs u t ξ
    have hinit := initial_zero N hφ hp.1 hs ξ
    refine upper_of_atLimit (a := (if N.param.stepCost (Fin.last _) - 1 = 0 then a else 0) +
      (if N.param.initCost (Fin.last _) + N.param.r - 1 = 0 then b else 0)) ?_
    unfold AtLimit at hchange hinit ⊢
    filter_upwards [hchange, hinit] with z hzc hzi
    simpa only [sub_add_cancel, add_zero] using hzc.add hzi

/-- Off the GP face the trajectory admits constant envelopes in the same-width definition [MP:606–611]. -/
theorem stable_of_conditions [NeZero d] (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) : Stable N := by
  have lift {s : Statistic k d} (h : Upper s) : StarUpper N s := by
    obtain ⟨B, _, hB⟩ := h
    exact ⟨fun _ => B, by simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using hB⟩
  refine ⟨(initial_iff N hφ hne).2 hp.1, fun u t ξ => ?_⟩
  obtain ⟨hx, hf⟩ := executed_bounds N hφ hp hs u t ξ
  exact ⟨fun kind l => lift (hx kind l), lift hf⟩

theorem uniformStable_of_conditions [NeZero d] (hφ : Smooth N.act) (hne : ∃ x, N.act x ≠ 0)
    (hp : N.param.Pseudostable) (hs : 1 / 2 < N.param.initCost (Fin.last _)) : UniformStable N := by
  have lift {s : Statistic k d} (h : Upper s) : UniformUpper N s := by
    obtain ⟨B, _, hB⟩ := h
    exact ⟨fun _ => B, by simpa only [widthScale, neg_zero, Real.rpow_zero, mul_one] using hB⟩
  refine ⟨(initial_iff N hφ hne).2 hp.1, fun u t ξ => ?_⟩
  obtain ⟨hx, hf⟩ := executed_bounds N hφ hp hs u t ξ
  exact ⟨fun kind l => lift (hx kind l), lift hf⟩

/-- The strict output facets kill both lifetime logit terms [MP:598–604]. -/
theorem trivial_of_strict_facets (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1/2 < N.param.initCost (Fin.last _)) (ho : ¬ N.param.ReadoutTight) : Trivial N := by
  intro u t ξ
  have hq : N.param.stepCost (Fin.last _) - 1 ≠ 0 :=
    fun h => ho (Or.inr (sub_eq_zero.mp h))
  have hr : N.param.initCost (Fin.last _) + N.param.r - 1 ≠ 0 :=
    fun h => ho (Or.inl (sub_eq_zero.mp h))
  obtain ⟨a, b, hab⟩ := atLimit_logit_change N hφ hp hs u t ξ
  simpa only [if_neg hq, if_neg hr, add_zero] using hab

/-- Read the input projection at layer zero and the last matrix output thereafter. -/
private def initialPreRow (ξ : Input d) : (j : ℕ) → (Fin (d + 1 + j) → ℝ) → ℝ
  | 0, v => (∑ b : Fin d, v b.castSucc * ξ b) * (1 / Real.sqrt d)
  | j + 1, v => v (Fin.natAdd (d + 1) (Fin.last j))

/-- A unary pseudo-Lipschitz test stays regular after the initial preactivation projection. -/
private theorem initialPreRow_joint (ξ : Input d) (a j : ℕ) {g : ℝ → ℝ}
    (hg : ∃ C p, Limits.PseudoLipschitz (fun v : Fin 1 → ℝ => g (v 0)) C p) :
    Joint (fun (_ : Fin a → ℝ) v => g (initialPreRow ξ j v)) := by
  let C (j : ℕ) : (Fin (a + (d + 1 + j)) → ℝ) →L[ℝ] ℝ :=
    match j with
    | 0 => (1 / Real.sqrt d) • ∑ b : Fin d,
        ξ b • ContinuousLinearMap.proj (Fin.natAdd a b.castSucc)
    | j + 1 => ContinuousLinearMap.proj (Fin.natAdd a (Fin.natAdd (d + 1) (Fin.last j)))
  let A : (Fin (a + (d + 1 + j)) → ℝ) →L[ℝ] (Fin 1 → ℝ) :=
    ContinuousLinearMap.pi fun _ => C j
  have hA (v : Fin (a + (d + 1 + j)) → ℝ) (i : Fin 1) :
      A v i = initialPreRow ξ j (fun b => v (Fin.natAdd a b)) := by
    cases j with
    | zero => simp [A, C, initialPreRow, ContinuousLinearMap.sum_apply, ContinuousLinearMap.smul_apply, smul_eq_mul, mul_comm]
    | succ j => simp only [A, C, ContinuousLinearMap.pi_apply, ContinuousLinearMap.proj_apply,
        initialPreRow]
  obtain ⟨L, p, hg⟩ := hg
  have hpl := Blocks.pl_comp_lin hg A (max 1 ‖A‖) (le_max_left _ _) A.map_zero (by
    intro v w
    rw [← A.map_sub]
    exact (A.le_opNorm (v - w)).trans
      (mul_le_mul_of_nonneg_right (le_max_right _ _) (norm_nonneg _)))
  change ∃ L' p', Limits.PseudoLipschitz
    (fun v => g (initialPreRow ξ j (fun b => v (Fin.natAdd a b)))) L' p'
  exact ⟨_, _, by simpa only [hA] using hpl⟩

/-- The last coordinate of an appended row is the last coordinate of its second part. -/
private theorem append_last {a m : ℕ} (u : Fin a → ℝ) (g : Fin (m + 1) → ℝ) :
    Fin.append u g (Fin.last (a + m)) = g (Fin.last m) := by
  rw [← Fin.natAdd_last, Fin.append_right]

/-- The initialization-only program reads either kind of feature on the original draw. -/
private theorem encode_initial_vector (hφ : Smooth N.act) (hi : N.param.InitStable)
    (kind : Feature) (l : Layer k) (ξ : Input d) :
    EncodedRows N (fun _ z => vector N kind (initWeights N.param z) l ξ) := by
  let P : Program k (d + 1) 0 :=
    { mat := fun j => if hj : j < k then some ⟨j, hj⟩ else none
      tr := fun _ => false
      σ := fun _ => 1
      φ := fun j _ v => N.act (initialPreRow ξ j v)
      ψ := fun _ _ _ => 0 }
  let f : Test 0 (d + 1) l.val := fun _ v =>
    match kind with
    | .pre => initialPreRow ξ l.val v
    | .post => N.act (initialPreRow ξ l.val v)
  have hact := hφ.2 N.act (by simp)
  refine ⟨0, l.val, Fin.elim0, P, f, ?_, ?_, ?_, ?_⟩
  · intro j
    by_cases hj : j < k
    · simpa only [P, Program.input, dif_pos hj] using initialPreRow_joint ξ (0 + j) j hact
    · have hz : P.input j = fun _ _ => 0 := by simp [P, Program.input, hj]
      rw [hz]
      refine ⟨0, 0, ?_⟩
      intro v w
      change |(0 : ℝ) - 0| ≤ 0 * _ * _
      simp only [sub_zero, abs_zero, zero_mul, le_refl]
  · exact fun _ => Or.inr ⟨fun _ => 0, continuous_const, fun _ _ => rfl⟩
  · cases kind with
    | pre =>
      have hid : ∃ C p, Limits.PseudoLipschitz (fun v : Fin 1 → ℝ => v 0) C p := by
        refine ⟨1, 0, ?_⟩
        intro v w
        simpa only [pow_zero, mul_one, one_mul, Pi.sub_apply, Real.norm_eq_abs] using
          norm_le_pi_norm (v - w) (0 : Fin 1)
      exact initialPreRow_joint ξ _ _ (g := id) hid
    | post => exact initialPreRow_joint ξ _ _ hact
  · intro n _ z i
    let c : Fin 0 → ℝ := fun j => (Fin.elim0 j : Register d).value N n z
    have hrows (j : Layer k) : ∀ i,
        (initWeights N.param z).h N.act ξ j i =
          initialPreRow ξ j.val (Fin.append (z.1 i) (P.rows j.val c z i)) := by
      induction j using Fin.induction with
      | zero =>
        intro i
        have hi₀ : N.param.initCost 0 = 0 := by
          simpa [AbcParam.firstIndicator] using hi.1 (0 : Layer k)
        have hfirst (b : Fin d) :
            Fin.append (z.1 i) (P.rows 0 c z i) b.castSucc = z.1 i b.castSucc :=
          Fin.append_left (z.1 i) (P.rows 0 c z i) b.castSucc
        simp only [Weights.h, Fin.induction_zero, Training.hid, initWeights, hi₀, widthScale,
          neg_zero, Real.rpow_zero, one_mul, Training.Ue, Ops.linear_apply, Fin.val_zero,
          initialPreRow, hfirst]
      | succ j ih =>
        intro i
        have hj : j.val < k := j.isLt
        have hnext : initialPreRow ξ (j.val + 1) (Fin.append (z.1 i) (P.rows (j.val + 1) c z i)) =
            Ops.linear (1 / Real.sqrt n) (blk z.2 j)
              (fun v => N.act (initialPreRow ξ j.val (Fin.append (z.1 v) (P.rows j.val c z v)))) i := by
          simp [initialPreRow, Program.rows, IV.gvarsV, P, Program.matIndex, hj, IV.inpV, fixed,
            Program.input, blk, zeroExtend, append_last]
        have hinput :
            (fun v => N.act (initialPreRow ξ j.val (Fin.append (z.1 v) (P.rows j.val c z v)))) =
            (initWeights N.param z).x N.act ξ j.castSucc :=
          funext fun v => congrArg N.act (ih v).symm
        have hj₀ : j.succ.val ≠ 0 := Nat.succ_ne_zero j.val
        have hs : N.param.initCost j.succ.castSucc = 1 / 2 := by
          simpa only [AbcParam.firstIndicator, if_neg hj₀, sub_zero] using hi.1 j.succ
        have hscale : widthScale n (N.param.initCost j.succ.castSucc) = 1 / Real.sqrt n := by
          simp only [hs, widthScale, Real.rpow_neg (Nat.cast_nonneg n), Real.sqrt_eq_rpow, one_div]
        change _ = initialPreRow ξ (j.val + 1) (Fin.append (z.1 i) (P.rows (j.val + 1) c z i))
        rw [hnext, hinput]
        simp only [Weights.h, Fin.induction_succ, initWeights, hscale, Weights.x, Ops.linear_apply,
          mul_one, Finset.sum_mul]
        exact Finset.sum_congr rfl fun v _ => by ring
    cases kind with
    | pre => exact hrows l i
    | post => exact congrArg N.act (hrows l i)

/-- Initial RMS converges on the given width law, including at the zero input. -/
private theorem initial_rms_limit (hφ : Smooth N.act) (hi : N.param.InitStable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (kind : Feature) (l : Layer k) (ξ : Input d) :
    ∃ a, AtLimit (fun _ z => Soundness.rms (vector N kind (initWeights N.param z) l ξ)) a := by
  have hvec := encode_initial_vector N hφ hi kind l ξ
  obtain ⟨a, ha⟩ := represented_limit N hφ hi hs _ (encode_row_gram N _ _ hvec hvec)
  refine ⟨Real.sqrt a, atLimit_rms ?_⟩
  unfold AtLimit at ha ⊢
  simpa only [Soundness.rms_sq, Training.gram, ← pow_two] using ha

/-- Empirical Cauchy–Schwarz in RMS units. -/
private theorem abs_gram_le_rms {n : ℕ} (v w : Fin n → ℝ) :
    |Training.gram v w| ≤ Soundness.rms v * Soundness.rms w := by
  refine abs_le_of_sq_le_sq ?_ (mul_nonneg (Soundness.rms_nonneg v) (Soundness.rms_nonneg w))
  simp only [mul_pow, Soundness.rms_sq, Training.gram, div_pow,
    div_mul_div_comm, ← pow_two (n : ℝ)]
  exact div_le_div_of_nonneg_right (Finset.sum_mul_sq_le_sq_mul_sq Finset.univ v w)
    (sq_nonneg (n : ℝ))

/-- A Gram term vanishes when the product of its limiting RMS norms is zero. -/
private theorem gram_tendsto_zero {v w : (n : ℕ) → Fin n → ℝ} {a b : ℝ}
    (hv : Tendsto (fun n => Soundness.rms (v n)) atTop (𝓝 a))
    (hw : Tendsto (fun n => Soundness.rms (w n)) atTop (𝓝 b)) (hab : a * b = 0) :
    Tendsto (fun n => Training.gram (v n) (w n)) atTop (𝓝 0) := by
  rw [tendsto_zero_iff_abs_tendsto_zero]
  refine squeeze_zero (fun _ => abs_nonneg _) (fun n => abs_gram_le_rms (v n) (w n)) ?_
  simpa only [hab] using hv.mul hw

/-- A positive prefix rate freezes each (pre)feature and its Gram [MP:612–618, eq:Zzt]. -/
theorem fixes_of_prefix_pos (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1/2 < N.param.initCost (Fin.last _)) (l : Layer k) (hl : 0 < prefixRate N.param l) :
    ∀ kind o, Fixes N kind o l := by
  intro kind o
  have hsq (u : Routine d) (t : ℕ) (ξ : Input d) :
      AtLimit (fun _ z => Soundness.rms (change N kind u t l ξ z) ^ 2) 0 := by
    obtain ⟨a, ha⟩ := represented_limit N hφ hp.1 hs _ (encode_hidden_change N hφ hp u t kind l ξ)
    have he : 0 < 2 * prefixRate N.param l := by linarith
    simpa only [if_neg he.ne'] using atLimit_unscale he.le ha
  cases o with
  | displacement => exact hsq
  | kernel =>
    intro u t ξ ζ
    obtain ⟨a, ha⟩ := initial_rms_limit N hφ hp.1 hs kind l ξ
    obtain ⟨b, hb⟩ := initial_rms_limit N hφ hp.1 hs kind l ζ
    have hξ : AtLimit (fun _ z => Soundness.rms (change N kind u t l ξ z)) 0 := by
      simpa only [Real.sqrt_zero] using atLimit_rms (hsq u t ξ)
    have hζ : AtLimit (fun _ z => Soundness.rms (change N kind u t l ζ z)) 0 := by
      simpa only [Real.sqrt_zero] using atLimit_rms (hsq u t ζ)
    unfold AtLimit at ha hb hξ hζ ⊢
    filter_upwards [ha, hb, hξ, hζ] with z hza hzb hzξ hzζ
    have hleft := gram_tendsto_zero hzξ hzb (zero_mul b)
    have hright := gram_tendsto_zero hza hzζ (mul_zero a)
    have hboth := gram_tendsto_zero hzξ hzζ (zero_mul (0 : ℝ))
    have hsum := (hleft.add hright).add hboth
    simp only [add_zero] at hsum
    apply hsum.congr
    intro n
    simp only [gramChange, change, Training.gram, Pi.sub_apply, sub_mul, mul_sub,
      Finset.sum_sub_distrib]
    ring

/-- Restore a width factor that converges to zero or one. -/
private theorem atLimit_of_normalized {s : Statistic k d} {e a : ℝ} (he : 0 ≤ e)
    (h : AtLimit (normalized s e) a) : ∃ b, AtLimit s b := by
  obtain ⟨c, hc⟩ : ∃ c : ℝ, Tendsto (fun n : ℕ => widthScale n e) atTop (𝓝 c) := by
    by_cases hz : e = 0
    · refine ⟨1, ?_⟩
      simpa only [widthScale, hz, neg_zero, Real.rpow_zero] using
        (tendsto_const_nhds : Tendsto (fun _ : ℕ => (1 : ℝ)) atTop (𝓝 1))
    · have he' : 0 < e := lt_of_le_of_ne he (Ne.symm hz)
      exact ⟨0, (tendsto_rpow_neg_atTop he').comp tendsto_natCast_atTop_atTop⟩
  refine ⟨a * c, ?_⟩
  unfold AtLimit at h ⊢
  filter_upwards [h] with z hz
  refine (hz.mul hc).congr' ?_
  filter_upwards [eventually_ne_atTop (0 : ℕ)] with n hn
  have hn' : 0 < (n : ℝ) := Nat.cast_pos.mpr (Nat.pos_of_ne_zero hn)
  have hScale : widthScale n e ≠ 0 := (Real.rpow_pos_of_pos hn' (-e)).ne'
  exact div_mul_cancel₀ (s n (z n)) hScale

/-- With vanishing initial logits every trained logit has a deterministic limit [MP:382–384, 593–597]. -/
theorem deterministic_logit (hφ : Smooth N.act) (hp : N.param.Pseudostable)
    (hs : 1 / 2 < N.param.initCost (Fin.last _)) (u : Routine d) (t : ℕ) (ξ : Input d) :
    ∃ a, AtLimit (logits N u t ξ) a := by
  let update : Statistic k d := fun _ z =>
    readoutUpdate (initWeights N.param z) (state N u t z) N.act ξ
  let feature : Statistic k d := fun _ z =>
    readoutOnFeatureChange (initWeights N.param z) (state N u t z) N.act ξ
  obtain ⟨hUpdate, hFeature⟩ := encode_readout_terms N hφ hp u t ξ
  obtain ⟨a, ha⟩ := represented_limit N hφ hp.1 hs _ hUpdate
  obtain ⟨b, hb⟩ := represented_limit N hφ hp.1 hs _ hFeature
  obtain ⟨a', ha'⟩ := atLimit_of_normalized (s := update) (sub_nonneg.mpr hp.2.2.1) ha
  obtain ⟨b', hb'⟩ := atLimit_of_normalized (s := feature) (sub_nonneg.mpr hp.2.2.2) hb
  have hInitial := initial_zero N hφ hp.1 hs ξ
  refine ⟨a' + b', ?_⟩
  unfold AtLimit at hInitial ha' hb' ⊢
  filter_upwards [hInitial, ha', hb'] with z hz hza hzb
  have hSum : Tendsto (fun n => initialLogit N ξ n (z n) + (update n (z n) + feature n (z n)))
      atTop (𝓝 (a' + b')) := by
    simpa only [zero_add] using hz.add (hza.add hzb)
  refine hSum.congr fun n => ?_
  have hChange : logits N u t ξ n (z n) - initialLogit N ξ n (z n) =
      update n (z n) + feature n (z n) :=
    logit_change (initWeights N.param (z n)) (state N u t (z n)) N.act ξ
  linarith only [hChange]

/-- TP4 thm:main (4), including the deterministic trained logits [MP:172–175, 593–597]. -/
theorem deterministic_of_zero_r (hφ : Smooth N.act) (hp : N.param.Pseudostable) (hr : N.param.r = 0) :
    (∀ ξ, AtLimit (initialLogit N ξ) 0) ∧
    ∀ u t ξ, ∃ a, AtLimit (logits N u t ξ) a := by
  have hs : 1 / 2 < N.param.initCost (Fin.last _) := by
    linarith [initCost_of_r_zero hp.2.2 hr]
  exact ⟨initial_zero N hφ hp.1 hs, deterministic_logit N hφ hp hs⟩

end TensorEngine.TP4Class.Analytic
