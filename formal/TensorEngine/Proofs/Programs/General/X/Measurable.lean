/- Measurability of the executed and resampled GenX programs and their answers. -/
import TensorEngine.Proofs.Programs.General.X.Umat
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : InMap) {n : ℕ}

lemma measurable_dot_of {Ω : Type*} [MeasurableSpace Ω] {f g : Ω → Fin n → ℝ} (hf : Measurable f)
    (hg : Measurable g) : Measurable fun ω => dotProduct (f ω) (g ω) := by
  unfold dotProduct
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

variable (hφ : Meas X)
include hφ

lemma measurable_qdG {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) (s : ℕ) : Measurable fun ω => qd (cls mat tr) X (G ω) s :=
  measurable_qd_of (cls mat tr) hφ hG s

lemma measurable_empGram_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) (a b : ℕ) : Measurable fun ω => empGram X (G ω) a b := by
  unfold empGram
  exact measurable_ip (measurable_xin_of hφ hG a) (measurable_xin_of hφ hG b)

lemma measurable_gsNrm_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) : Measurable fun ω => gsNrm (cls mat tr) (xin X (G ω)) k := by
  have hx : ∀ a, Measurable fun ω => xin X (G ω) a := fun a => measurable_xin_of hφ hG a
  have e : (fun ω => gsNrm (cls mat tr) (xin X (G ω)) k)
      = fun ω => cholRec (cls mat tr) (fun a b => ip (xin X (G ω) a) (xin X (G ω) b)) k k :=
    funext fun ω => (gs_chol (cls mat tr) (xin X (G ω)) k).2
  rw [e]
  exact measurable_cholRec (cls mat tr) (Γ := fun ω a b => ip (xin X (G ω) a) (xin X (G ω) b))
    (fun a b => measurable_ip (hx a) (hx b)) k k

lemma measurable_projOut_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {v : Ω → Fin n → ℝ} (hG : Measurable G) (hv : Measurable v) (c : Fin (2 * M)) (m : ℕ) :
    Measurable fun ω => projOut mat tr X (G ω) c m (v ω) := by
  unfold projOut
  refine measurable_vec_sub hv (measurable_vec_sum (f := fun (t : Fin m) ω =>
    if cls mat tr t = c then dotProduct (qd (cls mat tr) X (G ω) t) (v ω) • qd (cls mat tr) X (G ω) t else 0)
    _ fun t _ => ?_)
  by_cases h : cls mat tr t = c
  · simp only [h, if_true]
    exact measurable_vec_smul (measurable_dot_of (measurable_qdG mat tr X hφ hG t) hv)
      (measurable_qdG mat tr X hφ hG t)
  · simp only [h, if_false]
    exact measurable_const

lemma measurable_gam_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {a : Ω → ℕ → Fin n → ℝ} (hG : Measurable G) (ha : ∀ s, Measurable fun ω => a ω s) (s : ℕ) :
    Measurable fun ω => gam mat tr X (G ω) (a ω) s := by
  unfold gam
  refine measurable_vec_add (ha s) (measurable_vec_sum (f := fun (t : Fin s) ω =>
    if cls mat tr t = oppClass mat tr s then
      dotProduct (a ω t) (qd (cls mat tr) X (G ω) s) • qd (cls mat tr) X (G ω) t else 0) _ fun t _ => ?_)
  by_cases h : cls mat tr t = oppClass mat tr s
  · simp only [h, if_true]
    exact measurable_vec_smul (measurable_dot_of (ha t) (measurable_qdG mat tr X hφ hG s))
      (measurable_qdG mat tr X hφ hG t)
  · simp only [h, if_false]
    exact measurable_const

lemma measurable_newCoord_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {a : Ω → ℕ → Fin n → ℝ} (hG : Measurable G) (ha : ∀ s, Measurable fun ω => a ω s) :
    Measurable fun ω => newCoord mat tr X (G ω) (a ω) := by
  unfold newCoord
  have hL := measurable_cholRec (cls mat tr) (Γ := fun ω => empGram X (G ω))
    (fun a b => measurable_empGram_of X hφ hG a b)
  exact measurable_vec_sum (f := fun (s : Fin (k + 1)) ω =>
    cholRec (cls mat tr) (empGram X (G ω)) k s • gam mat tr X (G ω) (a ω) s) _ fun s _ =>
    measurable_vec_smul (hL k s) (measurable_gam_of mat tr X hφ hG ha s)

lemma measurable_Fprog : ∀ k, Measurable (Fprog mat tr X (n := n) k)
  | 0 => measurable_const
  | k + 1 => by
      have hG : Measurable fun A : Fin n → Fin (k + 1) → ℝ => Fprog mat tr X k (initCol A) :=
        (measurable_Fprog k).comp (measurable_initCol n k)
      have hN := measurable_newCoord_of mat tr X hφ hG (a := fun A s => colOf A s)
        (fun s => measurable_colOf_of measurable_id s)
      rw [measurable_pi_iff]
      intro i
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (((measurable_pi_apply i).comp hG).prodMk ((measurable_pi_apply i).comp hN))

lemma measurable_piPerp_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) (c : Fin (2 * M)) (l j : Fin n) :
    Measurable fun ω => piPerp (cls mat tr) X (G ω) c l j := by
  unfold piPerp
  refine measurable_const.sub (Finset.measurable_sum (f := fun (s : Fin k) ω => if cls mat tr s = c then
    qd (cls mat tr) X (G ω) s l * qd (cls mat tr) X (G ω) s j else 0) _ fun s _ => ?_)
  by_cases hm : cls mat tr (s : ℕ) = c
  · simp only [hm, if_true]
    exact ((measurable_pi_apply l).comp (measurable_qdG mat tr X hφ hG s)).mul
      ((measurable_pi_apply j).comp (measurable_qdG mat tr X hφ hG s))
  · simp only [hm, if_false]
    exact measurable_const

lemma measurable_Umat_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {W : Ω → Idx M n → ℝ} (hG : Measurable G) (hW : Measurable W) :
    Measurable fun ω => Umat mat tr X (G ω) (W ω) := by
  rw [measurable_pi_iff]
  intro c
  obtain ⟨w, i, j⟩ := c
  simp only [Umat]
  exact Finset.measurable_sum (f := fun l ω => ∑ m, piPerp (cls mat tr) X (G ω) (bClass w) i l * W ω (w, l, m)
      * piPerp (cls mat tr) X (G ω) (fClass w) m j) _ fun l _ =>
    Finset.measurable_sum (f := fun m ω => piPerp (cls mat tr) X (G ω) (bClass w) i l * W ω (w, l, m)
      * piPerp (cls mat tr) X (G ω) (fClass w) m j) _ fun m _ =>
      ((measurable_piPerp_of mat tr X hφ hG _ i l).mul ((measurable_pi_apply _).comp hW)).mul
        (measurable_piPerp_of mat tr X hφ hG _ m j)

lemma measurable_ansU_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {U : Ω → Idx M n → ℝ} (hG : Measurable G) (hU : Measurable U) :
    Measurable fun ω => ansU mat tr X (G ω) (U ω) := by
  have hq : ∀ l, Measurable fun ω => qd (cls mat tr) X (G ω) k l := fun l =>
    (measurable_pi_apply l).comp (measurable_qdG mat tr X hφ hG k)
  have hUc : ∀ c, Measurable fun ω => U ω c := fun c => (measurable_pi_apply c).comp hU
  rw [measurable_pi_iff]
  intro x
  cases htk : tr k
  · simp only [ansU, htk, Bool.false_eq_true, if_false]
    exact Finset.measurable_sum (f := fun j ω => U ω (mat k, x, j) * qd (cls mat tr) X (G ω) k j) _
      fun j _ => (hUc _).mul (hq j)
  · simp only [ansU, htk, if_true]
    exact Finset.measurable_sum (f := fun i ω => U ω (mat k, i, x) * qd (cls mat tr) X (G ω) k i) _
      fun i _ => (hUc _).mul (hq i)

lemma measurable_Ustep_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {U : Ω → Idx M n → ℝ} (hG : Measurable G) (hU : Measurable U) :
    Measurable fun ω => Ustep mat tr X (G ω) (U ω) := by
  have hq : ∀ l, Measurable fun ω => qd (cls mat tr) X (G ω) k l := fun l =>
    (measurable_pi_apply l).comp (measurable_qdG mat tr X hφ hG k)
  have hUc : ∀ c, Measurable fun ω => U ω c := fun c => (measurable_pi_apply c).comp hU
  rw [measurable_pi_iff]
  intro c
  obtain ⟨w, i, j⟩ := c
  by_cases hw : w = mat k
  · subst hw
    cases htk : tr k
    · simp only [Ustep, if_true, htk, Bool.false_eq_true, if_false]
      exact (hUc _).sub ((Finset.measurable_sum (f := fun l ω => U ω (mat k, i, l)
        * qd (cls mat tr) X (G ω) k l) _ fun l _ => (hUc _).mul (hq l)).mul (hq j))
    · simp only [Ustep, if_true, htk]
      exact (hUc _).sub ((hq i).mul (Finset.measurable_sum (f := fun l ω => qd (cls mat tr) X (G ω) k l
        * U ω (mat k, l, j)) _ fun l _ => (hq l).mul (hUc _)))
  · simp only [Ustep, hw, if_false]
    exact hUc _

lemma measurable_ansStepS_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {e : Ω → Fin n → ℝ} (hG : Measurable G) (he : Measurable e) :
    Measurable fun ω => ansStepS mat tr X (G ω) (e ω) := by
  unfold ansStepS
  exact Measurable.ite (measurableSet_eq_fun (measurable_gsNrm_of mat tr X hφ hG) measurable_const)
    measurable_const (measurable_projOut_of mat tr X hφ hG he _ _)

lemma measurable_ansR : ∀ k, Measurable (ansR mat tr X (M := M) (n := n) k)
  | 0 => measurable_const
  | k + 1 => by
      have ih := measurable_ansR k
      have hG : Measurable fun W : Idx M n → ℝ => Fprog mat tr X k (ansR mat tr X k W) :=
        (measurable_Fprog mat tr X hφ k).comp ih
      have hU := measurable_Umat_of mat tr X hφ hG measurable_id
      have hA := measurable_ansU_of mat tr X hφ hG hU
      have e : ansR mat tr X (M := M) (n := n) (k + 1) = fun (W : Idx M n → ℝ) i => Fin.snoc (α := fun _ => ℝ) (ansR mat tr X k W i)
          (ansU mat tr X (Fprog mat tr X k (ansR mat tr X k W))
            (Umat mat tr X (Fprog mat tr X k (ansR mat tr X k W)) W) i) := by
        funext W i
        show Fin.snoc (α := fun _ => ℝ) (ansR mat tr X k W i)
          (ansStep mat tr X (Fprog mat tr X k (ansR mat tr X k W)) W i) = _
        rw [ansStep_eq_ansU]
      rw [e, measurable_pi_iff]
      intro i
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (((measurable_pi_apply i).comp ih).prodMk ((measurable_pi_apply i).comp hA))

lemma measurable_ansS : ∀ k, Measurable (ansS mat tr X (n := n) k)
  | 0 => measurable_const
  | k + 1 => by
      have hA : Measurable fun E : Fin n → Fin (k + 1) → ℝ => ansS mat tr X k (initCol E) :=
        (measurable_ansS k).comp (measurable_initCol n k)
      have hG : Measurable fun E : Fin n → Fin (k + 1) → ℝ => Fprog mat tr X k (ansS mat tr X k (initCol E)) :=
        (measurable_Fprog mat tr X hφ k).comp hA
      have hlast : Measurable fun E : Fin n → Fin (k + 1) → ℝ => fun i' => E i' (Fin.last k) :=
        measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i)
      have hs := measurable_ansStepS_of mat tr X hφ hG hlast
      rw [measurable_pi_iff]
      intro i
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (((measurable_pi_apply i).comp hA).prodMk ((measurable_pi_apply i).comp hs))

lemma measurable_resGen (k : ℕ) : Measurable (resGen mat tr X (n := n) k) :=
  (measurable_Fprog mat tr X hφ k).comp (measurable_ansS mat tr X hφ k)

end Meas

variable {X} in
lemma measurable_gvarsX (hX : Meas X) (k : ℕ) : Measurable (gvarsT mat tr X n k) := by
  have e : gvarsT mat tr X n k = Fprog mat tr X k ∘ ansR mat tr X (n := n) k :=
    funext fun W => (gvarsT_eq_Fprog mat tr X W k).1
  rw [e]
  exact (measurable_Fprog mat tr _ hX k).comp (measurable_ansR mat tr _ hX k)

end TensorEngine.Programs.GenX
