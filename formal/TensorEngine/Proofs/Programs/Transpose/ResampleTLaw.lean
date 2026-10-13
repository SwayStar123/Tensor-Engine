/- Part (I) with transposes, the induction: the fibre step and the exact resampling law `resampleT_law`
   (class `FwdThenBwd`, every n). -/
import Mathlib.Analysis.Real.Sqrt
import Mathlib.Probability.Moments.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import TensorEngine.Proofs.Programs.Transpose.AlgebraT

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs

variable {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool) (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → ℝ) {n : ℕ}

/-! ### The reconstruction after a step -/

/-- The reconstruction at stage k + 1 is the split reconstruction with the new column e in place of W q_k. -/
lemma reconWith_snoc {k : ℕ} (G E : Fin n → Fin k → ℝ) (z e : Fin n → ℝ) (W : Idx M n → ℝ) :
    reconWith mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) (snocCol (E, e)) W
      = splitRecon mat σ φ G E e (restMap (mat k) (qd mat σ φ G k) W) := by
  funext c
  obtain ⟨w, i, j⟩ := c
  have hq : ∀ (z : Fin n → ℝ) (s : Fin k),
      qd mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) s = qd mat σ φ G s :=
    fun z s => qd_snoc mat σ φ G z s.isLt.le
  have hq' : ∀ (z : Fin n → ℝ), qd mat σ φ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) k
      = qd mat σ φ G k := fun z => qd_snoc mat σ φ G z le_rfl
  simp only [reconWith, splitRecon, Fin.sum_univ_castSucc, Fin.coe_castSucc, Fin.val_last, snocCol,
    Fin.snoc_castSucc, Fin.snoc_last, piPerp_snoc mat σ φ G, hq, hq']
  by_cases hw : w = mat k
  · subst hw
    simp only [ite_true, restMap, LinearMap.coe_mk, AddHom.coe_mk]
    congr 1
    have h2 : ∑ l, (∑ m, W (mat k, i, m) * projPerp (qd mat σ φ G k) m l) * piPerp mat σ φ G (mat k) l j
        = ∑ m, W (mat k, i, m) * (piPerp mat σ φ G (mat k) m j - qd mat σ φ G k m * qd mat σ φ G k j) := by
      simp_rw [sum_mul]
      rw [sum_comm]
      refine sum_congr rfl fun m _ => ?_
      rw [← projPerp_piPerp, mul_sum]
      exact sum_congr rfl fun l _ => by ring
    rw [h2]
  · have hw' : ∀ l, restMap (mat k) (qd mat σ φ G k) W (w, i, l) = W (w, i, l) := by
      intro l
      simp [restMap, hw]
    simp only [Ne.symm hw, hw, ite_false, sub_zero, add_zero, hw']

lemma mask_split_eq {k : ℕ} (hk : tr k = true) (G E : Fin n → Fin k → ℝ) (e : Fin n → ℝ) (v : Fin n → ℝ)
    (W : Idx M n → ℝ) :
    mask mat tr (k + 1) (splitRecon mat σ φ G E e (restMap (mat k) v W))
      = mask mat tr (k + 1) (reconWith mat σ φ G E W) := by
  funext c
  obtain ⟨w, i, j⟩ := c
  by_cases hw : w = mat k
  · have : finished mat tr (k + 1) w := ⟨k, Nat.lt_succ_self k, hw.symm, hk⟩
    simp [mask, this]
  · have hw' : ∀ l, restMap (mat k) v W (w, i, l) = W (w, i, l) := fun l => by simp [restMap, hw]
    simp only [mask, splitRecon, reconWith, hw, ite_false, add_zero, hw']

lemma mask_kill_recon {k : ℕ} (hk : tr k = true) (G E : Fin n → Fin k → ℝ) (W : Idx M n → ℝ) :
    mask mat tr (k + 1) (reconWith mat σ φ G E (killMap (mat k) W))
      = mask mat tr (k + 1) (reconWith mat σ φ G E W) := by
  funext c
  obtain ⟨w, i, j⟩ := c
  by_cases hw : w = mat k
  · have : finished mat tr (k + 1) w := ⟨k, Nat.lt_succ_self k, hw.symm, hk⟩
    simp [mask, this]
  · have hw' : ∀ l, killMap (mat k) W (w, i, l) = W (w, i, l) := fun l => by simp [killMap, hw]
    simp only [mask, reconWith, hw']

/-! ### One instruction, measurability -/

/-- One instruction of the executed program with transposes, on (G-vars, unfinished matrices). -/
def stepTT (n k : ℕ) (p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ)) :
    (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) :=
  (fun i => Fin.snoc (α := fun _ => ℝ) (p.1 i)
    ((if tr k then Ops.linearT (σ k / Real.sqrt n) (blk p.2 (mat k)) (fun j => φ k (p.1 j))
      else Ops.linear (σ k / Real.sqrt n) (blk p.2 (mat k)) (fun j => φ k (p.1 j))) i),
    mask mat tr (k + 1) p.2)

section Meas

variable {mat tr σ φ}
variable (hφ : ∀ k, Measurable (φ k))
include hφ

lemma measurable_partIn (k : ℕ) : Measurable (partIn mat σ φ k) := by
  unfold partIn
  refine Finset.measurable_sum (f := fun (s : Fin k) (u : Fin k → ℝ) => if mat s = mat k then inp σ φ k s u else 0)
    _ fun s _ => ?_
  by_cases h : mat (s : ℕ) = mat k
  · simp only [h, ite_true]
    exact measurable_inp σ hφ k s
  · simp only [h, ite_false]
    exact measurable_const

omit hφ in
lemma measurable_partOut (k : ℕ) : Measurable (partOut mat k) := by
  unfold partOut
  refine Finset.measurable_sum (f := fun (s : Fin k) (u : Fin k → ℝ) => if mat s = mat k then u s else 0)
    _ fun s _ => ?_
  by_cases h : mat (s : ℕ) = mat k
  · simp only [h, ite_true]
    exact measurable_pi_apply s
  · simp only [h, ite_false]
    exact measurable_const

lemma measurable_aHat_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) : Measurable fun ω => aHat σ φ (G ω) := by
  unfold aHat
  exact ((Finset.measurable_sum (f := fun i ω => inp σ φ k k (G ω i) ^ 2) _ fun i _ =>
    ((measurable_inp σ hφ k k).comp ((measurable_pi_apply i).comp hG)).pow_const 2).div_const _).sqrt

lemma measurable_bHat_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    {e : Ω → Fin n → ℝ} (hG : Measurable G) (he : Measurable e) :
    Measurable fun ω => bHat mat tr σ φ (G ω) (e ω) := by
  unfold bHat
  by_cases h : tr k = true
  · simp only [h, ite_true]
    have hGi : ∀ i, Measurable fun ω => G ω i := fun i => (measurable_pi_apply i).comp hG
    refine ((((Finset.measurable_sum (f := fun i ω => partOut mat k (G ω i) * inp σ φ k k (G ω i)) _ fun i _ =>
      ((measurable_partOut k).comp (hGi i)).mul ((measurable_inp σ hφ k k).comp (hGi i))).div_const _).sub
      ((measurable_aHat_of hφ hG).mul ((Finset.measurable_sum (f := fun i ω => partIn mat σ φ k (G ω i) * e ω i) _
        fun i _ => ((measurable_partIn hφ k).comp (hGi i)).mul ((measurable_pi_apply i).comp he)).div_const _))).div
      ((Finset.measurable_sum (f := fun i ω => partIn mat σ φ k (G ω i) ^ 2) _ fun i _ =>
        ((measurable_partIn hφ k).comp (hGi i)).pow_const 2).div_const _))
  · simp only [h]
    exact measurable_const

lemma measurable_resT : ∀ k, Measurable (resT mat tr σ φ n k)
  | 0 => measurable_const
  | k + 1 => by
      have hG : Measurable fun E : Fin n → Fin (k + 1) → ℝ => resT mat tr σ φ n k (initCol E) :=
        (measurable_resT k).comp (measurable_initCol n k)
      have hlast : Measurable fun E : Fin n → Fin (k + 1) → ℝ => fun i' => E i' (Fin.last k) :=
        measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp (measurable_pi_apply i)
      have hb := measurable_bHat_of (mat := mat) (tr := tr) (σ := σ) hφ hG hlast
      have ha := measurable_aHat_of (σ := σ) hφ hG
      rw [measurable_pi_iff]
      intro i
      have hsnd : Measurable fun E : Fin n → Fin (k + 1) → ℝ =>
          bHat mat tr σ φ (resT mat tr σ φ n k (initCol E)) (fun i' => E i' (Fin.last k))
            * partIn mat σ φ k (resT mat tr σ φ n k (initCol E) i)
          + aHat σ φ (resT mat tr σ φ n k (initCol E)) * E i (Fin.last k) :=
        (hb.mul ((measurable_partIn hφ k).comp ((measurable_pi_apply i).comp hG))).add
          (ha.mul ((measurable_pi_apply _).comp (measurable_pi_apply i)))
      have hfst : Measurable fun E : Fin n → Fin (k + 1) → ℝ => resT mat tr σ φ n k (initCol E) i :=
        (measurable_pi_apply i).comp hG
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (hfst.prodMk hsnd)

lemma measurable_qd_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G : Ω → Fin n → Fin k → ℝ}
    (hG : Measurable G) (s : ℕ) : Measurable fun ω => qd mat σ φ (G ω) s := by
  unfold qd
  refine measurable_vec_smul measurable_const ?_
  refine measurable_gsDir mat (x := fun ω => xin σ φ (G ω)) (fun a => ?_) s
  rw [measurable_pi_iff]
  intro j
  exact (measurable_inp σ hφ k a).comp ((measurable_pi_apply j).comp hG)

lemma measurable_reconWith_of {Ω : Type*} [MeasurableSpace Ω] {k : ℕ} {G E : Ω → Fin n → Fin k → ℝ}
    {W : Ω → Idx M n → ℝ} (hG : Measurable G) (hE : Measurable E) (hW : Measurable W) :
    Measurable fun ω => reconWith mat σ φ (G ω) (E ω) (W ω) := by
  rw [measurable_pi_iff]
  intro c
  obtain ⟨w, i, j⟩ := c
  have hq : ∀ (s : ℕ) (l : Fin n), Measurable fun ω => qd mat σ φ (G ω) s l :=
    fun s l => (measurable_pi_apply l).comp (measurable_qd_of hφ hG s)
  have hpi : ∀ l, Measurable fun ω => piPerp mat σ φ (G ω) w l j := by
    intro l
    unfold piPerp
    refine measurable_const.sub (Finset.measurable_sum (f := fun (s : Fin k) ω => if mat s = w then
      qd mat σ φ (G ω) s l * qd mat σ φ (G ω) s j else 0) _ fun s _ => ?_)
    by_cases hm : mat (s : ℕ) = w
    · simp only [hm, ite_true]
      exact (hq s l).mul (hq s j)
    · simp only [hm, ite_false]
      exact measurable_const
  simp only [reconWith]
  refine (Finset.measurable_sum (f := fun (s : Fin k) ω =>
      if mat s = w then E ω i s * qd mat σ φ (G ω) s j else 0) _ fun s _ => ?_).add
    (Finset.measurable_sum (f := fun l ω => W ω (w, i, l) * piPerp mat σ φ (G ω) w l j) _ fun l _ =>
      ((measurable_pi_apply _).comp hW).mul (hpi l))
  by_cases hm : mat (s : ℕ) = w
  · simp only [hm, ite_true]
    exact ((measurable_pi_apply s).comp ((measurable_pi_apply i).comp hE)).mul (hq s j)
  · simp only [hm, ite_false]
    exact measurable_const

lemma measurable_gvarsT : ∀ k, Measurable (gvarsT mat tr σ φ n k)
  | 0 => measurable_const
  | k + 1 => by
      have ih := measurable_gvarsT k
      rw [measurable_pi_iff]
      intro i
      have hlin : Measurable fun W : Idx M n → ℝ =>
          (if tr k then Ops.linearT (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (gvarsT mat tr σ φ n k W j))
            else Ops.linear (σ k / Real.sqrt n) (blk W (mat k)) (fun j => φ k (gvarsT mat tr σ φ n k W j))) i := by
        by_cases h : tr k = true
        · simp only [h, ite_true, Ops.linearT_apply, blk]
          exact (Finset.measurable_sum (f := fun j (W : Idx M n → ℝ) => φ k (gvarsT mat tr σ φ n k W j)
            * W (mat k, j, i)) _ fun j _ => ((hφ k).comp ((measurable_pi_apply j).comp ih)).mul
              (measurable_pi_apply _)).mul_const _
        · have h' : tr k = false := by simpa using h
          simp only [h', Bool.false_eq_true, if_false, Ops.linear_apply, blk]
          exact (Finset.measurable_sum (f := fun j (W : Idx M n → ℝ) => W (mat k, i, j)
            * φ k (gvarsT mat tr σ φ n k W j)) _ fun j _ => (measurable_pi_apply _).mul
              ((hφ k).comp ((measurable_pi_apply j).comp ih))).mul_const _
      have hfst : Measurable fun W : Idx M n → ℝ => gvarsT mat tr σ φ n k W i := (measurable_pi_apply i).comp ih
      exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
        (hfst.prodMk hlin)

lemma measurable_stepTT (k : ℕ) : Measurable (stepTT mat tr σ φ (M := M) n k) := by
  unfold stepTT
  refine Measurable.prodMk ?_ ((measurable_mask mat tr (k + 1)).comp measurable_snd)
  rw [measurable_pi_iff]
  intro i
  have hlin : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
      (if tr k then Ops.linearT (σ k / Real.sqrt n) (blk p.2 (mat k)) (fun j => φ k (p.1 j))
        else Ops.linear (σ k / Real.sqrt n) (blk p.2 (mat k)) (fun j => φ k (p.1 j))) i := by
    by_cases h : tr k = true
    · simp only [h, ite_true, Ops.linearT_apply, blk]
      exact (Finset.measurable_sum (f := fun j (p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ)) =>
        φ k (p.1 j) * p.2 (mat k, j, i)) _ fun j _ => ((hφ k).comp ((measurable_pi_apply j).comp measurable_fst)).mul
          ((measurable_pi_apply _).comp measurable_snd)).mul_const _
    · have h' : tr k = false := by simpa using h
      simp only [h', Bool.false_eq_true, if_false, Ops.linear_apply, blk]
      exact (Finset.measurable_sum (f := fun j (p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ)) =>
        p.2 (mat k, i, j) * φ k (p.1 j)) _ fun j _ => ((measurable_pi_apply _).comp measurable_snd).mul
          ((hφ k).comp ((measurable_pi_apply j).comp measurable_fst))).mul_const _
  have hfst : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) => p.1 i :=
    (measurable_pi_apply i).comp measurable_fst
  exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
    (hfst.prodMk hlin)

end Meas

/-! ### The fibre step and the induction -/

section Law

variable {mat tr σ φ}

lemma sum_sq_qd_of_ne (x : ℕ → Fin n → ℝ) {k : ℕ} (h0 : gsNrm mat x k ≠ 0) :
    ∑ j, ((Real.sqrt n)⁻¹ • gsDir mat x k) j ^ 2 = 1 := by
  have h1 := sum_smul_mul_smul (gsDir mat x k) (gsDir mat x k)
  rw [ip_dir_self, if_neg h0] at h1
  rw [← h1]
  exact sum_congr rfl fun j _ => sq _

lemma sum_sq_uT {k : ℕ} (G : Fin n → Fin k → ℝ) (h0 : aHat σ φ G ≠ 0) : ∑ i, uT σ φ G i ^ 2 = 1 := by
  have h1 := sum_smul_mul_smul (n := n) ((aHat σ φ G)⁻¹ • xin σ φ G k) ((aHat σ φ G)⁻¹ • xin σ φ G k)
  rw [ip_smul_left, ip_smul_right] at h1
  have ha : ip (xin σ φ G k) (xin σ φ G k) = aHat σ φ G ^ 2 := by
    rw [aHat_eq, Real.sq_sqrt (ip_self_nonneg _)]
  rw [ha] at h1
  have : (aHat σ φ G)⁻¹ * ((aHat σ φ G)⁻¹ * aHat σ φ G ^ 2) = 1 := by field_simp
  rw [this] at h1
  rw [← h1]
  exact sum_congr rfl fun i _ => sq _

variable (hφ : ∀ k, Measurable (φ k))
include hφ

/-- The fibre step with transposes: given the past E, the next instruction on the reconstructed unfinished
    matrices has the law of the resampled instruction with a fresh column. -/
theorem fibreT (k : ℕ) (hFB : FwdThenBwd mat tr (k + 1)) (E : Fin n → Fin k → ℝ) :
    (matsLaw M n).map (fun W => stepTT mat tr σ φ n k
        (resT mat tr σ φ n k E, mask mat tr k (reconWith mat σ φ (resT mat tr σ φ n k E) E W)))
      = ((stdPi n).prod (matsLaw M n)).map (fun q => (resT mat tr σ φ n (k + 1) (snocCol (E, q.1)),
          mask mat tr (k + 1) (reconWith mat σ φ (resT mat tr σ φ n (k + 1) (snocCol (E, q.1)))
            (snocCol (E, q.1)) q.2))) := by
  set G := resT mat tr σ φ n k E with hGdef
  have hblk : ∀ W, blk (mask mat tr k (reconWith mat σ φ G E W)) (mat k) = blk (reconWith mat σ φ G E W) (mat k) :=
    fun W => blk_mask mat tr hFB _
  have hbm : Measurable fun e : Fin n → ℝ => bHat mat tr σ φ G e :=
    measurable_bHat_of (σ := σ) hφ measurable_const measurable_id
  have hfirst : Measurable fun q : (Fin n → ℝ) × (Idx M n → ℝ) => fun i =>
      (Fin.snoc (α := fun _ => ℝ) (G i) (bHat mat tr σ φ G q.1 * partIn mat σ φ k (G i)
        + aHat σ φ G * q.1 i) : Fin (k + 1) → ℝ) := by
    rw [measurable_pi_iff]
    intro i
    exact (Continuous.finSnoc (A := fun _ => ℝ) continuous_fst continuous_snd).measurable.comp
      (measurable_const.prodMk (((hbm.comp measurable_fst).mul measurable_const).add
        (measurable_const.mul ((measurable_pi_apply i).comp measurable_fst))))
  cases htk : tr k
  · -- forward use (the matrix is fresh)
    set v := qd mat σ φ G k with hvdef
    set H : (Fin n → ℝ) × (Idx M n → ℝ) → (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) := fun q =>
      (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (bHat mat tr σ φ G q.1 * partIn mat σ φ k (G i)
        + aHat σ φ G * q.1 i), mask mat tr k (splitRecon mat σ φ G E q.1 q.2)) with hHdef
    have hH : Measurable H := hfirst.prodMk ((measurable_mask mat tr k).comp (measurable_splitRecon mat σ G E))
    have hb0 : ∀ e, bHat mat tr σ φ G e = 0 := fun e => by simp [bHat, htk]
    have hL : (fun W => stepTT mat tr σ φ n k (G, mask mat tr k (reconWith mat σ φ G E W)))
        = H ∘ fun W => (rowMap (mat k) v W, restMap (mat k) v W) := by
      funext W
      simp only [stepTT, Function.comp_apply, hHdef, htk, Bool.false_eq_true, if_false]
      refine Prod.ext ?_ ?_
      · funext i
        simp only
        rw [hblk, linear_reconWith_fwd mat tr σ φ hFB htk, hb0, zero_mul, zero_add]
      · simp only
        rw [mask_mask, mask_succ_false mat tr htk, reconWith_eq_split]
    have hR : (fun q : (Fin n → ℝ) × (Idx M n → ℝ) => (resT mat tr σ φ n (k + 1) (snocCol (E, q.1)),
        mask mat tr (k + 1) (reconWith mat σ φ (resT mat tr σ φ n (k + 1) (snocCol (E, q.1)))
          (snocCol (E, q.1)) q.2))) = H ∘ Prod.map id (restMap (mat k) v) := by
      funext q
      simp only [Function.comp_apply, Prod.map, hHdef]
      rw [resT_snocCol, reconWith_snoc, mask_succ_false mat tr htk]
      rfl
    rw [hL, hR]
    refine map_rowSplit (mat k) v H hH ?_
    have hno := fresh_of_false mat tr hFB htk
    by_cases h0 : gsNrm mat (xin σ φ G) k = 0
    · right
      have hv0 : v = 0 := by rw [hvdef, qd, gsDir_of_nrm_zero mat _ h0, smul_zero]
      have ha0 : aHat σ φ G = 0 := by rw [aHat_eq, ← h0, gsNrm, gsRes_fresh mat _ hno]
      refine ⟨hv0, fun a b => ?_⟩
      simp only [hHdef, hb0, ha0, zero_mul, add_zero]
      refine Prod.ext rfl ?_
      have hs : splitRecon mat σ φ G E a b = splitRecon mat σ φ G E 0 b := by
        funext c
        simp only [splitRecon, ← hvdef, hv0, Pi.zero_apply, mul_zero, zero_mul]
      simp only [hs]
    · left
      exact sum_sq_qd_of_ne _ h0
  · -- transposed use
    set u := uT σ φ G with hudef
    set H : (Fin n → ℝ) × (Idx M n → ℝ) → (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) := fun q =>
      (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (bHat mat tr σ φ G q.1 * partIn mat σ φ k (G i)
        + aHat σ φ G * q.1 i), mask mat tr (k + 1) (reconWith mat σ φ G E q.2)) with hHdef
    have hH : Measurable H := hfirst.prodMk ((measurable_mask mat tr (k + 1)).comp
      (measurable_reconWith_of hφ measurable_const measurable_const measurable_snd))
    have hL : (fun W => stepTT mat tr σ φ n k (G, mask mat tr k (reconWith mat σ φ G E W)))
        = H ∘ fun W => (colMap (mat k) u W, killMap (mat k) W) := by
      funext W
      simp only [stepTT, Function.comp_apply, hHdef, htk, if_true]
      refine Prod.ext ?_ ?_
      · funext i
        simp only
        rw [hblk, linearT_reconWith mat tr σ φ hFB htk E W i]
      · simp only
        rw [mask_mask, mask_kill_recon mat tr σ φ htk]
    have hR : (fun q : (Fin n → ℝ) × (Idx M n → ℝ) => (resT mat tr σ φ n (k + 1) (snocCol (E, q.1)),
        mask mat tr (k + 1) (reconWith mat σ φ (resT mat tr σ φ n (k + 1) (snocCol (E, q.1)))
          (snocCol (E, q.1)) q.2))) = H ∘ Prod.map id (killMap (mat k)) := by
      funext q
      simp only [Function.comp_apply, Prod.map, hHdef]
      rw [resT_snocCol, reconWith_snoc, mask_split_eq mat tr σ φ htk, mask_kill_recon mat tr σ φ htk]
      rfl
    rw [hL, hR]
    refine map_colSplit (mat k) u H hH ?_
    by_cases ha0 : aHat σ φ G = 0
    · right
      intro a b
      have hb : bHat mat tr σ φ G a = bHat mat tr σ φ G 0 := by simp [bHat, htk, ha0]
      simp only [hHdef, hb, ha0, zero_mul, add_zero]
    · left
      exact sum_sq_uT G ha0

set_option maxHeartbeats 400000 in
/-- **Exact resampling with transposes (joint form)**, class `FwdThenBwd`, every width n. -/
theorem resampleT_joint {K : ℕ} (hFB : FwdThenBwd mat tr K) : ∀ k, k ≤ K →
    (matsLaw M n).map (fun W => (gvarsT mat tr σ φ n k W, mask mat tr k W))
      = ((Limits.weightLaw n k).prod (matsLaw M n)).map
          (fun p => (resT mat tr σ φ n k p.1, mask mat tr k (reconWith mat σ φ (resT mat tr σ φ n k p.1) p.1 p.2)))
  | 0, _ => by
      have hrec : ∀ (E : Fin n → Fin 0 → ℝ) (W : Idx M n → ℝ), reconWith mat σ φ (resT mat tr σ φ n 0 E) E W = W := by
        intro E W
        funext c
        obtain ⟨w, i, j⟩ := c
        simp [reconWith, piPerp, mul_ite]
      have h1 : (fun p : (Fin n → Fin 0 → ℝ) × (Idx M n → ℝ) =>
          (resT mat tr σ φ n 0 p.1, mask mat tr 0 (reconWith mat σ φ (resT mat tr σ φ n 0 p.1) p.1 p.2)))
          = (fun W => (gvarsT mat tr σ φ n 0 W, mask mat tr 0 W)) ∘ Prod.snd := by
        funext p
        simp only [Function.comp_apply, hrec]
        refine Prod.ext ?_ rfl
        funext i j
        exact j.elim0
      have hg : Measurable fun W : Idx M n → ℝ => (gvarsT mat tr σ φ n 0 W, mask mat tr 0 W) :=
        (measurable_gvarsT hφ 0).prodMk (measurable_mask mat tr 0)
      rw [h1, ← Measure.map_map hg measurable_snd, Measure.map_snd_prod, measure_univ, one_smul]
  | k + 1, hk => by
      have ih := resampleT_joint hFB k (Nat.le_of_succ_le hk)
      have hFB' : FwdThenBwd mat tr (k + 1) := fun s t hst ht hm => hFB s t hst (lt_of_lt_of_le ht hk) hm
      have hT := measurable_stepTT (mat := mat) (tr := tr) (σ := σ) hφ (M := M) (n := n) k
      have e1 : (fun W => (gvarsT mat tr σ φ n (k + 1) W, mask mat tr (k + 1) W))
          = stepTT mat tr σ φ n k ∘ (fun W => (gvarsT mat tr σ φ n k W, mask mat tr k W)) := by
        funext W
        simp only [stepTT, Function.comp_apply]
        refine Prod.ext ?_ (mask_mask mat tr k W).symm
        funext i
        simp only
        rw [blk_mask mat tr hFB' W]
        rfl
      have hres := measurable_resT (mat := mat) (tr := tr) (σ := σ) hφ (n := n)
      have hrecm : ∀ k, Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
          mask mat tr k (reconWith mat σ φ (resT mat tr σ φ n k p.1) p.1 p.2) := fun k =>
        (measurable_mask mat tr k).comp (measurable_reconWith_of hφ ((hres k).comp measurable_fst)
          measurable_fst measurable_snd)
      have hg : Measurable fun W : Idx M n → ℝ => (gvarsT mat tr σ φ n k W, mask mat tr k W) :=
        (measurable_gvarsT hφ k).prodMk (measurable_mask mat tr k)
      have hp : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
          (resT mat tr σ φ n k p.1, mask mat tr k (reconWith mat σ φ (resT mat tr σ φ n k p.1) p.1 p.2)) :=
        ((hres k).comp measurable_fst).prodMk (hrecm k)
      have hp1 : Measurable fun p : (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) =>
          (resT mat tr σ φ n (k + 1) p.1,
            mask mat tr (k + 1) (reconWith mat σ φ (resT mat tr σ φ n (k + 1) p.1) p.1 p.2)) :=
        ((hres (k + 1)).comp measurable_fst).prodMk (hrecm (k + 1))
      rw [e1, ← Measure.map_map hT hg, ih, Measure.map_map hT hp]
      have hS : Measurable fun p : (Fin n → Fin k → ℝ) × ((Fin n → ℝ) × (Idx M n → ℝ)) =>
          (snocCol (p.1, p.2.1), p.2.2) :=
        ((measurable_snocCol n k).comp (measurable_fst.prodMk (measurable_fst.comp measurable_snd))).prodMk
          (measurable_snd.comp measurable_snd)
      have hF2 := hp1.comp hS
      have hR : ((Limits.weightLaw n (k + 1)).prod (matsLaw M n)).map
            (fun p => (resT mat tr σ φ n (k + 1) p.1,
              mask mat tr (k + 1) (reconWith mat σ φ (resT mat tr σ φ n (k + 1) p.1) p.1 p.2)))
          = ((Limits.weightLaw n k).prod ((stdPi n).prod (matsLaw M n))).map
            ((fun p : (Fin n → Fin (k + 1) → ℝ) × (Idx M n → ℝ) => (resT mat tr σ φ n (k + 1) p.1,
              mask mat tr (k + 1) (reconWith mat σ φ (resT mat tr σ φ n (k + 1) p.1) p.1 p.2))) ∘
              (fun p : (Fin n → Fin k → ℝ) × ((Fin n → ℝ) × (Idx M n → ℝ)) => (snocCol (p.1, p.2.1), p.2.2))) := by
        rw [weightLaw_eq_snocCol, prod_map_left _ _ (measurable_snocCol n k),
          Measure.map_map hp1 ((measurable_snocCol n k).prodMap measurable_id),
          ← Measure.prodAssoc_prod, Measure.map_map hF2 MeasurableEquiv.prodAssoc.measurable]
        congr 1
      rw [hR]
      exact map_prod_congr _ _ _ (hT.comp hp) hF2 (fun E => fibreT hφ k hFB' E)

/-- **Exact resampling with transposes.** For programs in which every matrix is used at most once forward and at
    most once transposed (forward first), the law of the G-vars at every width n is the law of the resampled
    program `resT`. -/
theorem resampleT_law (k : ℕ) (hFB : FwdThenBwd mat tr k) :
    (matsLaw M n).map (gvarsT mat tr σ φ n k) = (Limits.weightLaw n k).map (resT mat tr σ φ n k) := by
  have h := congrArg (Measure.map Prod.fst) (resampleT_joint (σ := σ) hφ (n := n) hFB k le_rfl)
  have hg : Measurable fun W : Idx M n → ℝ => (gvarsT mat tr σ φ n k W, mask mat tr k W) :=
    (measurable_gvarsT hφ k).prodMk (measurable_mask mat tr k)
  have hp : Measurable fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
      (resT mat tr σ φ n k p.1, mask mat tr k (reconWith mat σ φ (resT mat tr σ φ n k p.1) p.1 p.2)) :=
    ((measurable_resT hφ k).comp measurable_fst).prodMk ((measurable_mask mat tr k).comp
      (measurable_reconWith_of hφ ((measurable_resT hφ k).comp measurable_fst) measurable_fst measurable_snd))
  rw [Measure.map_map measurable_fst hg, Measure.map_map measurable_fst hp] at h
  have e : (Prod.fst ∘ fun p : (Fin n → Fin k → ℝ) × (Idx M n → ℝ) =>
      (resT mat tr σ φ n k p.1, mask mat tr k (reconWith mat σ φ (resT mat tr σ φ n k p.1) p.1 p.2)))
      = resT mat tr σ φ n k ∘ Prod.fst := rfl
  rw [e, ← Measure.map_map (measurable_resT hφ k) measurable_fst, Measure.map_fst_prod, measure_univ,
    one_smul] at h
  exact h

end Law

end TensorEngine.Programs
