import TensorEngine.Proofs.RankFree.AdmissionDefs
import TensorEngine.Proofs.RankFree.Reduction

open MeasureTheory
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

variable {M K L : ℕ} (P : Program M K L)

/-- Prefix execution on the independent innovation array. -/
abbrev Program.resRows (k n : ℕ) (E : Fin n → Row k) :=
  GenX.resGen P.mat P.tr P.input k E

/-- Masked answer on the resampled space. -/
abbrev Program.resAnswer {k n : ℕ} (E : Fin n → Row k) (t : ℕ) :=
  GenX.colOf (GenX.ansS P.mat P.tr P.input k E) t

/-- Normalized empirical residual direction in the resampled execution. -/
abbrev Program.resDir {k n : ℕ} (E : Fin n → Row k) (t : ℕ) :=
  gsDir (cls P.mat P.tr) (GenX.xin P.input (P.resRows k n E)) t

/-- Empirical pivot at a resampled use. -/
abbrev Program.resPivot {k n : ℕ} (E : Fin n → Row k) (t : ℕ) :=
  gsNrm (cls P.mat P.tr) (GenX.xin P.input (P.resRows k n E)) t

/-- The part of G_t left after subtracting its own innovation. -/
def Program.checkColumn {k n : ℕ} (t : ℕ) (E : Fin n → Row k) : Row n :=
  GenX.colOf (P.resRows k n E) t - P.resPivot E t • P.resAnswer E t

/-- The gate evaluated on a row with the innovation at t removed; only read scalars matter. -/
def Program.checkInput {k n : ℕ} {t : ℕ} (ht : t < k) (E : Fin n → Row k) : Row n :=
  fun i => P.φ k (Function.update (P.resRows k n E i) ⟨t, ht⟩ (P.checkColumn t E i),
    fun l => if reads (P.φ k) l true then P.emp (P.resRows k n E) l else 0)

/-- Borel function of the array with column t deleted, expressed by invariance under its replacement. -/
def OmitsColumn {k n : ℕ} {α : Type*} [MeasurableSpace α] (t : ℕ) (f : (Fin n → Row k) → α) : Prop :=
  Measurable f ∧ ∀ E E' : Fin n → Row k, (∀ (i : Fin n) (j : Fin k), (j : ℕ) ≠ t → E i j = E' i j) → f E = f E'

/-- A fixed ceiling on the resampled space. -/
def ResBdd {k : ℕ} (Y : ∀ n, (Fin n → Row k) → ℝ) : Prop :=
  ∃ T : ℝ, Rate.FastRate fun n => Limits.weightLaw n k {E | T < Y n E}

lemma substituted_gate_reads {k n : ℕ} {t : ℕ} (ht : t < k) (E : Fin n → Row k) :
    P.checkInput ht E = fun i =>
      P.φ k (Function.update (P.resRows k n E i) ⟨t, ht⟩ (P.checkColumn t E i),
        fun l => P.emp (P.resRows k n E) l) := by
  sorry

/-- Erratum: omit the innovation only for the substituted input, not the entire scalar prefix. -/
lemma substituted_input_omits {S : Set ℕ} {k t : ℕ} (hk : k < K)
    (h : P.Mixed S) (hs : P.SinglePivot S t k) (n : ℕ) :
    OmitsColumn t (P.checkInput (n := n) hs.opposite.1) := by
  sorry

lemma projection_data_omits {S : Set ℕ} {k t : ℕ} (hk : k < K)
    (h : P.Mixed S) (hs : P.SinglePivot S t k) (n : ℕ) :
    OmitsColumn t (fun E : Fin n → Row k => P.resPivot E t) ∧
    OmitsColumn t (fun E : Fin n → Row k => P.resDir E t) ∧
    OmitsColumn t (fun E : Fin n → Row k => GenX.projOut P.mat P.tr P.input
      (P.resRows k n E) (oppClass P.mat P.tr t) t) := by
  sorry

lemma substituted_input_ms {S : Set ℕ} {k t : ℕ} (hk : k < K)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hs : P.SinglePivot S t k) :
    ResBdd (fun n E => Stab.ms (P.checkInput (n := n) hs.opposite.1 E)) := by
  sorry

/-- The Gaussian estimate uses only omitted-column data, with no scalar-cube conditioning. -/
lemma independent_part_tail {k t r n : ℕ} (ht : t < k) (hr : 0 < r) (hn : 0 < n)
    (hcheck : OmitsColumn t (P.checkInput (n := n) ht))
    (hpivot : OmitsColumn t (fun E : Fin n → Row k => P.resPivot E t))
    (hdir : OmitsColumn t (fun E : Fin n → Row k => P.resDir E t))
    (hproj : OmitsColumn t (fun E : Fin n → Row k => GenX.projOut P.mat P.tr P.input
      (P.resRows k n E) (oppClass P.mat P.tr t) t)) :
    Limits.weightLaw n k {E |
      (Stab.ms (P.checkInput ht E)) ^ r <
        mom (2 * r) (ip (P.resAnswer E t) (P.checkInput ht E) • P.resDir E t)} ≤
      ENNReal.ofReal (2 * Real.exp (-(n : ℝ) ^ (1 / (r : ℝ)) / 2)) := by
  sorry

lemma independent_part_bdd {k t : ℕ} (ht : t < k) {r : ℕ} (hr : 0 < r)
    (hms : ResBdd (fun n E => Stab.ms (P.checkInput (n := n) ht E)))
    (htail : ∀ n > 0, Limits.weightLaw n k {E |
      (Stab.ms (P.checkInput (n := n) ht E)) ^ r <
        mom (2 * r) (ip (P.resAnswer E t) (P.checkInput ht E) • P.resDir E t)} ≤
      ENNReal.ofReal (2 * Real.exp (-(n : ℝ) ^ (1 / (r : ℝ)) / 2))) :
    ResBdd fun n E => mom (2 * r) (ip (P.resAnswer E t) (P.checkInput (n := n) ht E) • P.resDir E t) := by
  sorry

/-- The perturbation part uses the full scalar cube only through its fast complement bound. -/
lemma perturb_part_bdd {S : Set ℕ} {k t r : ℕ} (hk : k < K) (hr : 0 < r)
    (h : P.Mixed S) (hp : P.prefix .fast S k) (hs : P.SinglePivot S t k)
    (hsub : ∀ n (E : Fin n → Row k), P.checkInput hs.opposite.1 E = fun i =>
      P.φ k (Function.update (P.resRows k n E i) ⟨t, hs.opposite.1⟩ (P.checkColumn t E i),
        fun l => P.emp (P.resRows k n E) l)) :
    ResBdd fun n (E : Fin n → Row k) => mom (2 * r)
      (ip (P.resAnswer E t) (GenX.xin P.input (P.resRows k n E) k - P.checkInput hs.opposite.1 E) •
        P.resDir E t) := by
  sorry

lemma zdot_of_resampled_parts {k t r : ℕ} (hk : k < K) (ht : t < k) (hr : 0 < r)
    (hX : GenX.Meas P.input)
    (ha : ResBdd fun n E =>
      mom (2 * r) (ip (P.resAnswer E t) (P.checkInput (n := n) ht E) • P.resDir E t))
    (hb : ResBdd fun n (E : Fin n → Row k) => mom (2 * r)
      (ip (P.resAnswer E t) (GenX.xin P.input (P.resRows k n E) k - P.checkInput ht E) • P.resDir E t)) :
    Mode.fast.bdd fun n W => mom (2 * r) (NoRank.zdot P.mat P.tr P.input n K W k t) := by
  sorry

lemma zdot_single_pivot (S : Set ℕ) {k t : ℕ} (hk : k < K) (h : P.Mixed S)
    (hp : P.prefix .fast S k) (hs : P.SinglePivot S t k) :
    ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (NoRank.zdot P.mat P.tr P.input n K W k t) := by
  intro r hr
  have ht := hs.opposite.1
  have hj := substituted_input_omits P hk h hs
  have hd := projection_data_omits P hk h hs
  have ha := independent_part_bdd P ht hr (substituted_input_ms P hk h hp hs)
    (fun n hn => independent_part_tail P ht hr hn (hj n) (hd n).1 (hd n).2.1 (hd n).2.2)
  have hb := perturb_part_bdd P hk hr h hp hs (fun _ => substituted_gate_reads P ht)
  exact zdot_of_resampled_parts P hk ht hr (input_measurable P S h) ha hb

end TensorEngine.Programs.RankFree
