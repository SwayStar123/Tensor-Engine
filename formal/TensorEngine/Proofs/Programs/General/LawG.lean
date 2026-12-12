/- General NETSOR⊤, part (I): exact resampling (`resampleGen_law`). Any number of forward and transposed uses of
   each matrix, in any order; every width n; no nondegeneracy hypothesis.

   Invariant (`resampleGen_joint`): the answers of the executed program together with the unrevealed part
   Π_Y W Π_X have the law of the resampled answers (driven by an iid N(0, 1) array) together with the unrevealed
   part of an independent copy of the matrices. One step (`fibreG`) is rank-one conditioning: a forward use reveals
   W q (independent of W (I − q qᵀ), `rank_one`), a transposed use reveals Wᵀ q (independent of (I − q qᵀ) W,
   `col_rest`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Limits.Gaussian
import TensorEngine.Proofs.Programs.General.Umat
import TensorEngine.Proofs.Programs.Plumbing
import TensorEngine.Proofs.Programs.GSMeas

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-- One instruction on (answers, unrevealed part). -/
def stepU (k : ℕ) (p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ)) : (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) :=
  (fun i => Fin.snoc (α := fun _ => ℝ) (p.1 i) (ansU mat tr σ φ (Fprog mat tr σ φ k p.1) p.2 i),
    Ustep mat tr σ φ (Fprog mat tr σ φ k p.1) p.2)

/-- The executed program's answers and unrevealed part. -/
def jointR (k : ℕ) (W : Idx M n → ℝ) : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) :=
  (ansR mat tr σ φ k W, Umat mat tr σ φ (Fprog mat tr σ φ k (ansR mat tr σ φ k W)) W)

/-- The resampled answers and the unrevealed part of an independent copy. -/
def jointS (k : ℕ) (p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ)) : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) :=
  (ansS mat tr σ φ k p.1, Umat mat tr σ φ (Fprog mat tr σ φ k (ansS mat tr σ φ k p.1)) p.2)

/-! ### Algebra of one step -/

lemma Fprog_snoc {k : ℕ} (A : Fin n → Fin k → ℝ) (a : Fin n → ℝ) :
    Fprog mat tr σ φ (k + 1) (fun i => Fin.snoc (α := fun _ => ℝ) (A i) (a i))
      = fun i => Fin.snoc (α := fun _ => ℝ) (Fprog mat tr σ φ k A i)
          (newCoord mat tr σ φ (Fprog mat tr σ φ k A)
            (colOf (fun i => Fin.snoc (α := fun _ => ℝ) (A i) (a i))) i) := by
  have h : (fun i' => Fin.init (Fin.snoc (α := fun _ => ℝ) (A i') (a i'))) = A :=
    funext fun i' => Fin.init_snoc _ _
  show (fun i => Fin.snoc (α := fun _ => ℝ)
    (Fprog mat tr σ φ k (fun i' => Fin.init (Fin.snoc (α := fun _ => ℝ) (A i') (a i'))) i)
    (newCoord mat tr σ φ (Fprog mat tr σ φ k (fun i' => Fin.init (Fin.snoc (α := fun _ => ℝ) (A i') (a i'))))
      (colOf (fun i => Fin.snoc (α := fun _ => ℝ) (A i) (a i))) i)) = _
  rw [h]

lemma Umat_Fprog_snoc {k : ℕ} (A : Fin n → Fin k → ℝ) (a : Fin n → ℝ) (W : Idx M n → ℝ) :
    Umat mat tr σ φ (Fprog mat tr σ φ (k + 1) (fun i => Fin.snoc (α := fun _ => ℝ) (A i) (a i))) W
      = Ustep mat tr σ φ (Fprog mat tr σ φ k A) (Umat mat tr σ φ (Fprog mat tr σ φ k A) W) := by
  rw [Fprog_snoc]
  exact Umat_snoc mat tr σ φ (Fprog mat tr σ φ k A) W _

lemma ansS_snocCol (k : ℕ) (E : Fin n → Fin k → ℝ) (e : Fin n → ℝ) :
    ansS mat tr σ φ (k + 1) (snocCol (E, e)) = fun i => Fin.snoc (α := fun _ => ℝ) (ansS mat tr σ φ k E i)
      (ansStepS mat tr σ φ (Fprog mat tr σ φ k (ansS mat tr σ φ k E)) e i) := by
  have h1 : (fun i' => Fin.init (snocCol (E, e) i')) = E := initCol_snocCol E e
  have h2 : (fun i' => snocCol (E, e) i' (Fin.last k)) = e := by
    funext i'
    simp [snocCol]
  show (fun i => Fin.snoc (α := fun _ => ℝ) (ansS mat tr σ φ k (fun i' => Fin.init (snocCol (E, e) i')) i)
    (ansStepS mat tr σ φ (Fprog mat tr σ φ k (ansS mat tr σ φ k (fun i' => Fin.init (snocCol (E, e) i'))))
      (fun i' => snocCol (E, e) i' (Fin.last k)) i)) = _
  rw [h1, h2]

lemma stepU_exec (k : ℕ) (W : Idx M n → ℝ) :
    stepU mat tr σ φ k (jointR mat tr σ φ k W) = jointR mat tr σ φ (k + 1) W := by
  have hA : ansR mat tr σ φ (k + 1) W = fun i => Fin.snoc (α := fun _ => ℝ) (ansR mat tr σ φ k W i)
      (ansStep mat tr σ φ (Fprog mat tr σ φ k (ansR mat tr σ φ k W)) W i) := rfl
  unfold jointR
  rw [hA, Umat_Fprog_snoc]
  simp only [stepU, ansStep_eq_ansU]

/-- The executed answer is the resampled answer evaluated at the revealed vector W q or Wᵀ q. -/
lemma ansStep_eq_S {k : ℕ} (G : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) :
    ansStep mat tr σ φ G W = ansStepS mat tr σ φ G
      (if tr k then colMap (mat k) (qd (cls mat tr) σ φ G k) W else rowMap (mat k) (qd (cls mat tr) σ φ G k) W) := by
  have hv : (if tr k then fun j => ∑ i, W (mat k, i, j) * qd (cls mat tr) σ φ G k i
      else fun i => ∑ j, W (mat k, i, j) * qd (cls mat tr) σ φ G k j)
      = (if tr k then colMap (mat k) (qd (cls mat tr) σ φ G k) W
          else rowMap (mat k) (qd (cls mat tr) σ φ G k) W) := by
    split_ifs <;> rfl
  unfold ansStep ansStepS
  rw [hv]
  by_cases h0 : gsNrm (cls mat tr) (xin σ φ G) k = 0
  · rw [if_pos h0]
    have hq : qd (cls mat tr) σ φ G k = 0 := by rw [qd, gsDir_of_nrm_zero _ _ h0, smul_zero]
    have h1 : colMap (M := M) (mat k) (0 : Fin n → ℝ) W = 0 := by
      funext j
      simp [colMap]
    have h2 : rowMap (M := M) (mat k) (0 : Fin n → ℝ) W = 0 := by
      funext i
      simp [rowMap]
    rw [hq, h1, h2, ite_self, projOut_zero]
  · rw [if_neg h0]

lemma Umat_zero (G : Fin n → Fin 0 → ℝ) (W : Idx M n → ℝ) : Umat mat tr σ φ G W = W := by
  funext c
  obtain ⟨w, i, j⟩ := c
  simp [Umat, piPerp, mul_ite, ite_mul]

/-! ### Measurability -/

lemma measurable_dot_of {Ω : Type*} [MeasurableSpace Ω] {f g : Ω → Fin n → ℝ} (hf : Measurable f)
    (hg : Measurable g) : Measurable fun ω => dot (f ω) (g ω) := by
  unfold dot
  exact Finset.measurable_sum (f := fun i ω => f ω i * g ω i) _ fun i _ =>
    ((measurable_pi_apply i).comp hf).mul ((measurable_pi_apply i).comp hg)

lemma measurable_vec_add {Ω : Type*} [MeasurableSpace Ω] {u v : Ω → Fin n → ℝ}
    (hu : Measurable u) (hv : Measurable v) : Measurable fun ω => u ω + v ω := by
  rw [measurable_pi_iff]
  intro j
  simp only [Pi.add_apply]
  exact ((measurable_pi_apply j).comp hu).add ((measurable_pi_apply j).comp hv)

lemma measurable_colOf_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {A : Ω → Fin n → Fin k → ℝ}
    (hA : Measurable A) (s : ℕ) : Measurable fun ω => colOf (A ω) s := by
  unfold colOf
  rw [measurable_pi_iff]
  intro i
  by_cases h : s < k
  · simp only [dif_pos h]
    exact (measurable_pi_apply _).comp ((measurable_pi_apply i).comp hA)
  · simp only [dif_neg h]
    exact measurable_const

section Meas

variable (hφ : ∀ k, Measurable (φ k))
include hφ

lemma measurable_qdG {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) (s : ℕ) : Measurable fun ω => qd (cls mat tr) σ φ (G ω) s := by
  unfold qd
  refine measurable_vec_smul measurable_const ?_
  refine measurable_gsDir (cls mat tr) (x := fun ω => xin σ φ (G ω)) (fun a => ?_) s
  rw [measurable_pi_iff]
  intro j
  exact (measurable_inp σ hφ k a).comp ((measurable_pi_apply j).comp hG)

lemma measurable_empGram_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) (a b : ℕ) : Measurable fun ω => empGram σ φ (G ω) a b := by
  unfold empGram
  exact (Finset.measurable_sum (f := fun i ω => inp σ φ k a (G ω i) * inp σ φ k b (G ω i)) _ fun i _ =>
    ((measurable_inp σ hφ k a).comp ((measurable_pi_apply i).comp hG)).mul
      ((measurable_inp σ hφ k b).comp ((measurable_pi_apply i).comp hG))).div_const _

lemma measurable_gsNrm_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) : Measurable fun ω => gsNrm (cls mat tr) (xin σ φ (G ω)) k := by
  have hx : ∀ a, Measurable fun ω => xin σ φ (G ω) a := fun a =>
    measurable_pi_iff.2 fun j => (measurable_inp σ hφ k a).comp ((measurable_pi_apply j).comp hG)
  have e : (fun ω => gsNrm (cls mat tr) (xin σ φ (G ω)) k)
      = fun ω => cholRec (cls mat tr) (fun a b => ip (xin σ φ (G ω) a) (xin σ φ (G ω) b)) k k :=
    funext fun ω => (gs_chol (cls mat tr) (xin σ φ (G ω)) k).2
  rw [e]
  exact measurable_cholRec (cls mat tr) (Γ := fun ω a b => ip (xin σ φ (G ω) a) (xin σ φ (G ω) b))
    (fun a b => measurable_ip (hx a) (hx b)) k k

lemma measurable_projOut_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {v : Ω → Fin n → ℝ} (hG : Measurable G) (hv : Measurable v) (c : Fin (2 * M)) (m : ℕ) :
    Measurable fun ω => projOut mat tr σ φ (G ω) c m (v ω) := by
  unfold projOut
  refine measurable_vec_sub hv (measurable_vec_sum (f := fun (t : Fin m) ω =>
    if cls mat tr t = c then dot (qd (cls mat tr) σ φ (G ω) t) (v ω) • qd (cls mat tr) σ φ (G ω) t else 0)
    _ fun t _ => ?_)
  by_cases h : cls mat tr t = c
  · simp only [h, if_true]
    exact measurable_vec_smul (measurable_dot_of (measurable_qdG mat tr σ φ hφ hG t) hv)
      (measurable_qdG mat tr σ φ hφ hG t)
  · simp only [h, if_false]
    exact measurable_const

lemma measurable_gam_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {a : Ω → ℕ → Fin n → ℝ} (hG : Measurable G) (ha : ∀ s, Measurable fun ω => a ω s) (s : ℕ) :
    Measurable fun ω => gam mat tr σ φ (G ω) (a ω) s := by
  unfold gam
  refine measurable_vec_add (ha s) (measurable_vec_sum (f := fun (t : Fin s) ω =>
    if cls mat tr t = oppClass mat tr s then
      dot (a ω t) (qd (cls mat tr) σ φ (G ω) s) • qd (cls mat tr) σ φ (G ω) t else 0) _ fun t _ => ?_)
  by_cases h : cls mat tr t = oppClass mat tr s
  · simp only [h, if_true]
    exact measurable_vec_smul (measurable_dot_of (ha t) (measurable_qdG mat tr σ φ hφ hG s))
      (measurable_qdG mat tr σ φ hφ hG t)
  · simp only [h, if_false]
    exact measurable_const

lemma measurable_newCoord_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {a : Ω → ℕ → Fin n → ℝ} (hG : Measurable G) (ha : ∀ s, Measurable fun ω => a ω s) :
    Measurable fun ω => newCoord mat tr σ φ (G ω) (a ω) := by
  unfold newCoord
  have hL := measurable_cholRec (cls mat tr) (Γ := fun ω => empGram σ φ (G ω))
    (fun a b => measurable_empGram_of σ φ hφ hG a b)
  exact measurable_vec_sum (f := fun (s : Fin (k + 1)) ω =>
    cholRec (cls mat tr) (empGram σ φ (G ω)) k s • gam mat tr σ φ (G ω) (a ω) s) _ fun s _ =>
    measurable_vec_smul (hL k s) (measurable_gam_of mat tr σ φ hφ hG ha s)

lemma measurable_Fprog : ∀ k, Measurable (Fprog mat tr σ φ (n := n) k)
  | 0 => measurable_const
  | k + 1 => by
      have hG : Measurable fun A : Fin n → Fin (k + 1) → ℝ => Fprog mat tr σ φ k (initCol A) :=
        (measurable_Fprog k).comp (measurable_initCol n k)
      have hN := measurable_newCoord_of mat tr σ φ hφ hG (a := fun A s => colOf A s)
        (fun s => measurable_colOf_of measurable_id s)
      rw [measurable_pi_iff]
      intro i
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (((measurable_pi_apply i).comp hG).prodMk ((measurable_pi_apply i).comp hN))

lemma measurable_piPerp_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) (c : Fin (2 * M)) (l j : Fin n) :
    Measurable fun ω => piPerp (cls mat tr) σ φ (G ω) c l j := by
  unfold piPerp
  refine measurable_const.sub (Finset.measurable_sum (f := fun (s : Fin k) ω => if cls mat tr s = c then
    qd (cls mat tr) σ φ (G ω) s l * qd (cls mat tr) σ φ (G ω) s j else 0) _ fun s _ => ?_)
  by_cases hm : cls mat tr (s : ℕ) = c
  · simp only [hm, if_true]
    exact ((measurable_pi_apply l).comp (measurable_qdG mat tr σ φ hφ hG s)).mul
      ((measurable_pi_apply j).comp (measurable_qdG mat tr σ φ hφ hG s))
  · simp only [hm, if_false]
    exact measurable_const

lemma measurable_Umat_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {W : Ω → Idx M n → ℝ} (hG : Measurable G) (hW : Measurable W) :
    Measurable fun ω => Umat mat tr σ φ (G ω) (W ω) := by
  rw [measurable_pi_iff]
  intro c
  obtain ⟨w, i, j⟩ := c
  simp only [Umat]
  exact Finset.measurable_sum (f := fun l ω => ∑ m, piPerp (cls mat tr) σ φ (G ω) (bClass w) i l * W ω (w, l, m)
      * piPerp (cls mat tr) σ φ (G ω) (fClass w) m j) _ fun l _ =>
    Finset.measurable_sum (f := fun m ω => piPerp (cls mat tr) σ φ (G ω) (bClass w) i l * W ω (w, l, m)
      * piPerp (cls mat tr) σ φ (G ω) (fClass w) m j) _ fun m _ =>
      ((measurable_piPerp_of mat tr σ φ hφ hG _ i l).mul ((measurable_pi_apply _).comp hW)).mul
        (measurable_piPerp_of mat tr σ φ hφ hG _ m j)

lemma measurable_ansU_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {U : Ω → Idx M n → ℝ} (hG : Measurable G) (hU : Measurable U) :
    Measurable fun ω => ansU mat tr σ φ (G ω) (U ω) := by
  have hq : ∀ l, Measurable fun ω => qd (cls mat tr) σ φ (G ω) k l := fun l =>
    (measurable_pi_apply l).comp (measurable_qdG mat tr σ φ hφ hG k)
  have hUc : ∀ c, Measurable fun ω => U ω c := fun c => (measurable_pi_apply c).comp hU
  rw [measurable_pi_iff]
  intro x
  cases htk : tr k
  · simp only [ansU, htk, Bool.false_eq_true, if_false]
    exact Finset.measurable_sum (f := fun j ω => U ω (mat k, x, j) * qd (cls mat tr) σ φ (G ω) k j) _
      fun j _ => (hUc _).mul (hq j)
  · simp only [ansU, htk, if_true]
    exact Finset.measurable_sum (f := fun i ω => U ω (mat k, i, x) * qd (cls mat tr) σ φ (G ω) k i) _
      fun i _ => (hUc _).mul (hq i)

lemma measurable_Ustep_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {U : Ω → Idx M n → ℝ} (hG : Measurable G) (hU : Measurable U) :
    Measurable fun ω => Ustep mat tr σ φ (G ω) (U ω) := by
  have hq : ∀ l, Measurable fun ω => qd (cls mat tr) σ φ (G ω) k l := fun l =>
    (measurable_pi_apply l).comp (measurable_qdG mat tr σ φ hφ hG k)
  have hUc : ∀ c, Measurable fun ω => U ω c := fun c => (measurable_pi_apply c).comp hU
  rw [measurable_pi_iff]
  intro c
  obtain ⟨w, i, j⟩ := c
  by_cases hw : w = mat k
  · subst hw
    cases htk : tr k
    · simp only [Ustep, if_true, htk, Bool.false_eq_true, if_false]
      exact (hUc _).sub ((Finset.measurable_sum (f := fun l ω => U ω (mat k, i, l)
        * qd (cls mat tr) σ φ (G ω) k l) _ fun l _ => (hUc _).mul (hq l)).mul (hq j))
    · simp only [Ustep, if_true, htk]
      exact (hUc _).sub ((hq i).mul (Finset.measurable_sum (f := fun l ω => qd (cls mat tr) σ φ (G ω) k l
        * U ω (mat k, l, j)) _ fun l _ => (hq l).mul (hUc _)))
  · simp only [Ustep, hw, if_false]
    exact hUc _

lemma measurable_ansStepS_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {e : Ω → Fin n → ℝ} (hG : Measurable G) (he : Measurable e) :
    Measurable fun ω => ansStepS mat tr σ φ (G ω) (e ω) := by
  unfold ansStepS
  exact Measurable.ite (measurableSet_eq_fun (measurable_gsNrm_of mat tr σ φ hφ hG) measurable_const)
    measurable_const (measurable_projOut_of mat tr σ φ hφ hG he _ _)

lemma measurable_ansR : ∀ k, Measurable (ansR mat tr σ φ (M := M) (n := n) k)
  | 0 => measurable_const
  | k + 1 => by
      have ih := measurable_ansR k
      have hG : Measurable fun W : Idx M n → ℝ => Fprog mat tr σ φ k (ansR mat tr σ φ k W) :=
        (measurable_Fprog mat tr σ φ hφ k).comp ih
      have hU := measurable_Umat_of mat tr σ φ hφ hG measurable_id
      have hA := measurable_ansU_of mat tr σ φ hφ hG hU
      have e : ansR mat tr σ φ (M := M) (n := n) (k + 1) = fun (W : Idx M n → ℝ) i => Fin.snoc (α := fun _ => ℝ) (ansR mat tr σ φ k W i)
          (ansU mat tr σ φ (Fprog mat tr σ φ k (ansR mat tr σ φ k W))
            (Umat mat tr σ φ (Fprog mat tr σ φ k (ansR mat tr σ φ k W)) W) i) := by
        funext W i
        show Fin.snoc (α := fun _ => ℝ) (ansR mat tr σ φ k W i)
          (ansStep mat tr σ φ (Fprog mat tr σ φ k (ansR mat tr σ φ k W)) W i) = _
        rw [ansStep_eq_ansU]
      rw [e, measurable_pi_iff]
      intro i
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (((measurable_pi_apply i).comp ih).prodMk ((measurable_pi_apply i).comp hA))

lemma measurable_ansS : ∀ k, Measurable (ansS mat tr σ φ (n := n) k)
  | 0 => measurable_const
  | k + 1 => by
      have hA : Measurable fun E : Fin n → Fin (k + 1) → ℝ => ansS mat tr σ φ k (initCol E) :=
        (measurable_ansS k).comp (measurable_initCol n k)
      have hG : Measurable fun E : Fin n → Fin (k + 1) → ℝ => Fprog mat tr σ φ k (ansS mat tr σ φ k (initCol E)) :=
        (measurable_Fprog mat tr σ φ hφ k).comp hA
      have hlast : Measurable fun E : Fin n → Fin (k + 1) → ℝ => fun i' => E i' (Fin.last k) :=
        measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i)
      have hs := measurable_ansStepS_of mat tr σ φ hφ hG hlast
      rw [measurable_pi_iff]
      intro i
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (((measurable_pi_apply i).comp hA).prodMk ((measurable_pi_apply i).comp hs))

lemma measurable_resGen (k : ℕ) : Measurable (resGen mat tr σ φ (n := n) k) :=
  (measurable_Fprog mat tr σ φ hφ k).comp (measurable_ansS mat tr σ φ hφ k)

lemma measurable_stepU (k : ℕ) : Measurable (stepU mat tr σ φ (M := M) (n := n) k) := by
  have hG : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => Fprog mat tr σ φ k p.1 :=
    (measurable_Fprog mat tr σ φ hφ k).comp measurable_fst
  have hA := measurable_ansU_of mat tr σ φ hφ hG measurable_snd
  unfold stepU
  refine Measurable.prodMk ?_ (measurable_Ustep_of mat tr σ φ hφ hG measurable_snd)
  rw [measurable_pi_iff]
  intro i
  exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
    (((measurable_pi_apply i).comp measurable_fst).prodMk ((measurable_pi_apply i).comp hA))

lemma measurable_jointR (k : ℕ) : Measurable (jointR mat tr σ φ (M := M) (n := n) k) := by
  have hA := measurable_ansR mat tr σ φ hφ (M := M) (n := n) k
  exact hA.prodMk (measurable_Umat_of mat tr σ φ hφ ((measurable_Fprog mat tr σ φ hφ k).comp hA) measurable_id)

lemma measurable_jointS (k : ℕ) : Measurable (jointS mat tr σ φ (M := M) (n := n) k) := by
  have hA : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => ansS mat tr σ φ k p.1 :=
    (measurable_ansS mat tr σ φ hφ k).comp measurable_fst
  exact hA.prodMk (measurable_Umat_of mat tr σ φ hφ ((measurable_Fprog mat tr σ φ hφ k).comp hA) measurable_snd)

end Meas

/-! ### The fibre step and the induction -/

section Law

variable (hφ : ∀ k, Measurable (φ k))
include hφ

/-- **The fibre step.** Given the past resampled answers, the next use of a matrix, read on the unrevealed part of
    an independent copy, has the law of the resampled answer with a fresh N(0, 1) column; the unrevealed part
    after the step is that of an independent copy. Rank-one conditioning on W q (forward) or Wᵀ q (transposed)
    when the input's residual is nonzero; otherwise the fresh column is not used. -/
theorem fibreG (k : ℕ) (E : Fin n → Fin k → ℝ) :
    (matsLaw M n).map (fun W => stepU mat tr σ φ k (jointS mat tr σ φ k (E, W)))
      = ((stdPi n).prod (matsLaw M n)).map (fun q => jointS mat tr σ φ (k + 1) (snocCol (E, q.1), q.2)) := by
  set A := ansS mat tr σ φ k E with hAdef
  set G := Fprog mat tr σ φ k A with hGdef
  set v := qd (cls mat tr) σ φ G k with hvdef
  set H : (Fin n → ℝ) × (Idx M n → ℝ) → (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) := fun q =>
    (fun i => Fin.snoc (α := fun _ => ℝ) (A i) (ansStepS mat tr σ φ G q.1 i), Umat mat tr σ φ G q.2) with hHdef
  have hH : Measurable H := by
    refine Measurable.prodMk ?_ (measurable_Umat_of mat tr σ φ hφ measurable_const measurable_snd)
    have hs := measurable_ansStepS_of mat tr σ φ hφ (G := fun _ : (Fin n → ℝ) × (Idx M n → ℝ) => G)
      measurable_const measurable_fst
    rw [measurable_pi_iff]
    intro i
    exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
      (measurable_const.prodMk ((measurable_pi_apply i).comp hs))
  have hRfun : (fun q : (Fin n → ℝ) × (Idx M n → ℝ) => jointS mat tr σ φ (k + 1) (snocCol (E, q.1), q.2))
      = fun q => ((fun i => Fin.snoc (α := fun _ => ℝ) (A i) (ansStepS mat tr σ φ G q.1 i)),
          Ustep mat tr σ φ G (Umat mat tr σ φ G q.2)) := by
    funext q
    simp only [jointS]
    rw [ansS_snocCol, Umat_Fprog_snoc]
  have hstep : ∀ W, stepU mat tr σ φ k (jointS mat tr σ φ k (E, W))
      = ((fun i => Fin.snoc (α := fun _ => ℝ) (A i) (ansStep mat tr σ φ G W i)),
          Ustep mat tr σ φ G (Umat mat tr σ φ G W)) := by
    intro W
    simp only [stepU, jointS, ansStep_eq_ansU]
    rfl
  rw [hRfun]
  have hn0 : gsNrm (cls mat tr) (xin σ φ G) k = 0 → v = 0 := fun h0 => by
    rw [hvdef, qd, gsDir_of_nrm_zero _ _ h0, smul_zero]
  have hign : gsNrm (cls mat tr) (xin σ φ G) k = 0 → ∀ a b, H (a, b) = H (0, b) := by
    intro h0 a b
    simp only [hHdef, ansStepS, if_pos h0]
  cases htk : tr k
  · -- forward use: reveal W q
    have hL : (fun W => stepU mat tr σ φ k (jointS mat tr σ φ k (E, W)))
        = H ∘ fun W => (rowMap (mat k) v W, restMap (mat k) v W) := by
      funext W
      rw [hstep, Function.comp_apply, ansStep_eq_S, Ustep_Umat_fwd mat tr σ φ G W htk]
      simp only [htk, Bool.false_eq_true, if_false, hHdef]
      rfl
    have hR : (fun q : (Fin n → ℝ) × (Idx M n → ℝ) =>
        ((fun i => Fin.snoc (α := fun _ => ℝ) (A i) (ansStepS mat tr σ φ G q.1 i)),
          Ustep mat tr σ φ G (Umat mat tr σ φ G q.2))) = H ∘ Prod.map id (restMap (mat k) v) := by
      funext q
      rw [Ustep_Umat_fwd mat tr σ φ G q.2 htk]
      rfl
    rw [hL, hR]
    refine map_rowSplit (mat k) v H hH ?_
    by_cases h0 : gsNrm (cls mat tr) (xin σ φ G) k = 0
    · exact Or.inr ⟨hn0 h0, hign h0⟩
    · exact Or.inl (sum_sq_qd_of_ne (mat := cls mat tr) _ h0)
  · -- transposed use: reveal Wᵀ q
    have hL : (fun W => stepU mat tr σ φ k (jointS mat tr σ φ k (E, W)))
        = H ∘ fun W => (colMap (mat k) v W, restMapT (mat k) v W) := by
      funext W
      rw [hstep, Function.comp_apply, ansStep_eq_S, Ustep_Umat_bwd mat tr σ φ G W htk]
      simp only [htk, if_true, hHdef]
      rfl
    have hR : (fun q : (Fin n → ℝ) × (Idx M n → ℝ) =>
        ((fun i => Fin.snoc (α := fun _ => ℝ) (A i) (ansStepS mat tr σ φ G q.1 i)),
          Ustep mat tr σ φ G (Umat mat tr σ φ G q.2))) = H ∘ Prod.map id (restMapT (mat k) v) := by
      funext q
      rw [Ustep_Umat_bwd mat tr σ φ G q.2 htk]
      rfl
    rw [hL, hR]
    refine map_colSplitT (mat k) v H hH ?_
    by_cases h0 : gsNrm (cls mat tr) (xin σ φ G) k = 0
    · exact Or.inr ⟨hn0 h0, hign h0⟩
    · exact Or.inl (sum_sq_qd_of_ne (mat := cls mat tr) _ h0)

set_option maxHeartbeats 400000 in
/-- **Exact resampling, general NETSOR⊤ (joint form).** Every width n, no nondegeneracy hypothesis. -/
theorem resampleGen_joint : ∀ k,
    (matsLaw M n).map (jointR mat tr σ φ k)
      = ((Limits.weightLaw n k).prod (matsLaw M n)).map (jointS mat tr σ φ k)
  | 0 => by
      have h1 : jointS mat tr σ φ (M := M) (n := n) 0 = jointR mat tr σ φ 0 ∘ Prod.snd := by
        funext p
        simp only [jointS, jointR, Function.comp_apply, Umat_zero]
        refine Prod.ext ?_ rfl
        funext i j
        exact j.elim0
      rw [h1, ← Measure.map_map (measurable_jointR mat tr σ φ hφ 0) measurable_snd, Measure.map_snd_prod,
        measure_univ, one_smul]
  | k + 1 => by
      have ih := resampleGen_joint k
      have hT := measurable_stepU mat tr σ φ hφ (M := M) (n := n) k
      have e1 : jointR mat tr σ φ (M := M) (n := n) (k + 1) = stepU mat tr σ φ k ∘ jointR mat tr σ φ k := by
        funext W
        exact (stepU_exec mat tr σ φ k W).symm
      have hg := measurable_jointR mat tr σ φ hφ (M := M) (n := n) k
      have hp := measurable_jointS mat tr σ φ hφ (M := M) (n := n) k
      have hp1 := measurable_jointS mat tr σ φ hφ (M := M) (n := n) (k + 1)
      rw [e1, ← Measure.map_map hT hg, ih, Measure.map_map hT hp]
      have hS : Measurable fun p : (Fin n → Fin k → ℝ) × ((Fin n → ℝ) × (Idx M n → ℝ)) =>
          (snocCol (p.1, p.2.1), p.2.2) :=
        ((measurable_snocCol n k).comp (measurable_fst.prodMk (measurable_fst.comp measurable_snd))).prodMk
          (measurable_snd.comp measurable_snd)
      have hF2 := hp1.comp hS
      have hR : ((Limits.weightLaw n (k + 1)).prod (matsLaw M n)).map (jointS mat tr σ φ (k + 1))
          = ((Limits.weightLaw n k).prod ((stdPi n).prod (matsLaw M n))).map
            (jointS mat tr σ φ (k + 1) ∘
              (fun p : (Fin n → Fin k → ℝ) × ((Fin n → ℝ) × (Idx M n → ℝ)) => (snocCol (p.1, p.2.1), p.2.2))) := by
        rw [weightLaw_eq_snocCol, prod_map_left _ _ (measurable_snocCol n k),
          Measure.map_map hp1 ((measurable_snocCol n k).prodMap measurable_id),
          ← Measure.prodAssoc_prod, Measure.map_map hF2 MeasurableEquiv.prodAssoc.measurable]
        congr 1
      rw [hR]
      exact map_prod_congr _ _ _ (hT.comp hp) hF2 (fun E => fibreG mat tr σ φ hφ k E)

/-- **Exact resampling, general NETSOR⊤.** For any program in which each matrix is used any number of times
    forward (W x) and transposed (Wᵀ y), in any order, the law of the G-vars at every width n is the law of the
    resampled program `resGen` (answers Π_opp e^k, e iid N(0, 1)). No nondegeneracy hypothesis. -/
theorem resampleGen_law (k : ℕ) :
    (matsLaw M n).map (gvarsT mat tr σ φ n k) = (Limits.weightLaw n k).map (resGen mat tr σ φ k) := by
  have h := congrArg (Measure.map (fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => Fprog mat tr σ φ k p.1))
    (resampleGen_joint mat tr σ φ hφ (n := n) k)
  have hF : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => Fprog mat tr σ φ k p.1 :=
    (measurable_Fprog mat tr σ φ hφ k).comp measurable_fst
  rw [Measure.map_map hF (measurable_jointR mat tr σ φ hφ k),
    Measure.map_map hF (measurable_jointS mat tr σ φ hφ k)] at h
  have e1 : (fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => Fprog mat tr σ φ k p.1) ∘ jointR mat tr σ φ k
      = gvarsT mat tr σ φ n k := funext fun W => ((gvarsT_eq_Fprog mat tr σ φ W k).1).symm
  have e2 : (fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => Fprog mat tr σ φ k p.1) ∘ jointS mat tr σ φ k
      = resGen mat tr σ φ k ∘ Prod.fst := rfl
  rw [e1, e2, ← Measure.map_map (measurable_resGen mat tr σ φ hφ k) measurable_fst, Measure.map_fst_prod,
    measure_univ, one_smul] at h
  exact h

end Law

end TensorEngine.Programs
