import TensorEngine.Proofs.BorelFeedback.VarDim.ActiveWindow
import TensorEngine.Proofs.BorelFeedback.VarDim.WindowEnvelope
import TensorEngine.Proofs.BorelFeedback.FiniteSpanBorel

open Set Finset MeasureTheory Filter
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.BorelFeedback.VarDim

open Programs Programs.Measurable VardimReal VardimReal.Forward
variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M L K k : ℕ}
variable {P : Program C M L} {v : Convention} {p : Scales} {F : Filter (PosProfile C)}
variable {q : StagePolicy L}

omit [Fintype C] [Nonempty C] in
/-- The active policy includes measurability of every effective gate and scalar instruction. -/
lemma valid_jointBorel (h : Valid P p q K) : P.jointBorel K := by
  have aux (hs : P.scalarRegular p K) :
      ∀ j, match P.scalar j with
        | .map Φ => Measurable Φ
        | .moment _ => True := by
    intro j
    have hj := hs.2 j
    generalize hh : P.scalar j = instr at hj ⊢
    cases instr with
    | map Φ => exact hj.1
    | moment ψ => trivial
  cases q with
  | restricted =>
    obtain ⟨hs, hg, hm⟩ := (show RestrictedHyp P p K from h)
    refine ⟨⟨fun k hk => (hg k hk).1, ?_⟩, aux hs⟩
    intro j
    have hj := hm j
    generalize hh : P.scalar j = instr at hj ⊢
    cases instr with
    | map Φ => trivial
    | moment ψ => exact hj.1
  | hybrid ds b =>
    obtain ⟨he, hg, hm⟩ := h
    refine ⟨⟨fun k hk => (hg k hk).1, ?_⟩, aux he.scalar⟩
    intro j
    have hj := hm j
    generalize hh : P.scalar j = instr at hj ⊢
    cases instr with
    | map Φ => trivial
    | moment ψ => exact hj.1

private lemma measurable_window_fold {Ω α : Type*} [MeasurableSpace Ω] [MeasurableSpace α] (n : ℕ) :
    ∀ f : Fin n → Ω → α → α,
      (∀ i (x : Ω → α), Measurable x → Measurable (fun ω => f i ω (x ω))) →
        ∀ x : Ω → α, Measurable x → Measurable (fun ω => Fin.foldl n (fun s i => f i ω s) (x ω)) := by
  induction n with
  | zero =>
    intro f hf x hx
    simpa using hx
  | succ n ih =>
    intro f hf x hx
    simpa only [Fin.foldl_succ] using ih (fun i => f i.succ)
      (fun i => hf i.succ) (fun ω => f 0 ω (x ω)) (hf 0 x hx)

/-- Empirical feedback scalars are a finite fold of measurable window averages. -/
lemma measurable_window_scalars_with (h : P.jointBorel K) (n : PosProfile C)
    (seed : Fin L → Option ℝ) (N k : ℕ) :
    Measurable (P.scalarsWith n seed (k := k) (N := N)) := by
  unfold Program.scalarsWith
  apply measurable_window_fold
  · intro j x hx
    split_ifs with hj
    · have hvalue : Measurable fun G : Fin N → Row k =>
          match seed j with
          | some a => a
          | none => match P.scalar j with
            | .map Φ => Φ (prior j (x G))
            | .moment ψ => winAvg (n.1 (P.momentClass j)) (fun i =>
                ψ (GenX.restrRow hj (P.mask (P.momentClass j) (G i)), prior j (x G))) := by
        cases hs : seed j with
        | some a => simpa only [hs] using (measurable_const : Measurable fun _ : Fin N → Row k => a)
        | none =>
          simp only [hs]
          have hm := h.2 j
          have hi := h.1.2 j
          generalize he : P.scalar j = instr at hm hi ⊢
          cases instr with
          | map Φ =>
            exact hm.comp (measurable_pi_iff.2 fun i => (measurable_pi_apply _).comp hx)
          | moment ψ =>
            apply measurable_winAvg
            intro i
            have hrow : Measurable fun G : Fin N → Row k => GenX.restrRow hj (G i) :=
              measurable_pi_iff.2 fun a => (measurable_pi_apply _).comp (measurable_pi_apply i)
            have h := hi.comp (hrow.prodMk hx)
            exact h
      refine measurable_pi_iff.2 fun i => ?_
      by_cases hi : i = j
      · subst i
        simp only [Function.update_self]
        convert hvalue using 1
      · simp only [Function.update_of_ne hi]
        exact (measurable_pi_apply i).comp hx
    · exact hx
  · exact measurable_const

lemma measurable_window_scalars (h : P.jointBorel K) (n : PosProfile C) (N k : ℕ) :
    Measurable (P.scalarsWith n (fun _ => none) (k := k) (N := N)) :=
  measurable_window_scalars_with h n (fun _ => none) N k

/-- A simulation relation is preserved by two finite scalar folds. -/
private lemma scalar_fold_relation {α β : Type*} (R : α → β → Prop) (d : ℕ) :
    ∀ (f : α → Fin d → α) (g : β → Fin d → β),
      (∀ i x y, R x y → R (f x i) (g y i)) →
      ∀ x y, R x y → R (Fin.foldl d f x) (Fin.foldl d g y) := by
  induction d with
  | zero => intro _ _ _ _ _ h; exact h
  | succ d ih =>
    intro f g hfg x y hxy
    rw [Fin.foldl_succ, Fin.foldl_succ]
    exact ih _ _ (fun i => hfg i.succ) _ _ (hfg 0 x y hxy)

/-- A scalar visible at an earlier prefix is unchanged by extending the row array. -/
lemma window_scalars_prefix (n : PosProfile C) (seed : Fin L → Option ℝ)
    {a k N : ℕ} (hak : a ≤ k) (G : Fin N → Row k) :
    ∀ j : Fin L, P.time j ≤ a →
      P.scalarsWith n seed (fun i => GenX.restrRow hak (G i)) j = P.scalarsWith n seed G j := by
  let R (t t' : Row L) := ∀ j : Fin L, P.time j ≤ a → t j = t' j
  change R _ _
  unfold Program.scalarsWith
  apply scalar_fold_relation R L
  · intro i x y hxy j hj
    by_cases hij : j = i
    · subst j
      have he : prior i x = prior i y := by
        funext l
        exact hxy (Fin.castLT l (l.isLt.trans i.isLt))
          ((P.ordered (show Fin.castLT l (l.isLt.trans i.isLt) ≤ i from l.isLt.le)).trans hj)
      simp only [dif_pos hj, dif_pos (hj.trans hak), Function.update_self, he]
      rfl
    · by_cases hi : P.time i ≤ a
      · simp [hi, hi.trans hak, Function.update_of_ne hij, hxy j hj]
      · by_cases hik : P.time i ≤ k
        · simp [hi, hik, Function.update_of_ne hij, hxy j hj]
        · simp [hi, hik, hxy j hj]
  · exact fun _ _ => rfl

/-- A retained input may use the terminal scalar vector: its unread slots do not matter. -/
lemma window_xin_eq (n : PosProfile C) (seed : Fin L → Option ℝ) (G : Fin (Width n) → Row k)
    {a : ℕ} (ha : a ≤ k) (i : Fin (Width n)) :
    GenX.xin (P.paddedWith v n seed) G a i =
      if i.val < n.1 (P.inputClass a) then
        √((Width n : ℝ) / n.1 (P.normalizer v a)) * P.gate a (GenX.restrRow ha (G i)) (P.scalarsWith n seed G)
      else 0 := by
  simp only [GenX.xin, dif_pos ha, Program.paddedWith]
  split_ifs
  · congr 1
    unfold Program.gate BorelFeedback.Program.input
    apply congrArg (fun t => P.φ a (P.mask (P.inputClass a) (GenX.restrRow ha (G i)), t))
    funext j
    exact window_scalars_prefix n seed ha G j.val j.property
  · rfl

/-- Only inputs through the requested prefix need be measurable. -/
def clipInput (X : GenX.InMap) (K : ℕ) : GenX.InMap :=
  fun k G => if k < K then X k G else 0

lemma clip_xin (X : GenX.InMap) {n k K : ℕ} (hk : k < K) (G : Fin n → Row k) :
    GenX.xin (clipInput X K) G = GenX.xin X G := by
  funext j
  by_cases hj : j ≤ k
  · simp [GenX.xin, hj, clipInput, hj.trans_lt hk]
  · simp [GenX.xin, hj]

/-- The resampler depends only on the input columns actually read at that width. -/
lemma resampling_of_xin_eq (mat : ℕ → Fin M) (tr : ℕ → Bool) (X Y : GenX.InMap)
    (K n k : ℕ) (hk : k ≤ K)
    (h : ∀ i < K, ∀ G : Fin n → Row i, GenX.xin X G = GenX.xin Y G) :
    GenX.resGen mat tr X (n := n) k = GenX.resGen mat tr Y k := by
  have hp (i : ℕ) (hi : i ≤ K) (E : Fin n → Row i) :
      GenX.Fprog mat tr X i E = GenX.Fprog mat tr Y i E := by
    induction i with
    | zero => rfl
    | succ i ih =>
      have hi' : i < K := hi
      have hGram (G : Fin n → Row i) :
          GenX.empGram X G = GenX.empGram Y G := by
        unfold GenX.empGram
        rw [h i hi' G]
      simp only [GenX.Fprog, ih hi'.le, GenX.newCoord, GenX.gam, hGram, GenX.qd, h i hi']
  have ha (i : ℕ) (hi : i ≤ K) (E : Fin n → Row i) :
      GenX.ansS mat tr X i E = GenX.ansS mat tr Y i E := by
    induction i with
    | zero => rfl
    | succ i ih =>
      have hi' : i < K := hi
      simp only [GenX.ansS, ih hi'.le, hp i hi'.le, GenX.ansStepS, GenX.projOut, GenX.qd, h i hi']
  funext E
  simp only [GenX.resGen, ha k hk, hp k hk]

lemma clip_resampling (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap) (K n k : ℕ) (hk : k ≤ K) :
    GenX.resGen mat tr (clipInput X K) (n := n) k = GenX.resGen mat tr X k :=
  resampling_of_xin_eq mat tr (clipInput X K) X K n k hk (fun _ hi G => clip_xin X hi G)

lemma execution_of_xin_eq (mat : ℕ → Fin M) (tr : ℕ → Bool) (X Y : GenX.InMap)
    (K n k : ℕ) (hk : k ≤ K)
    (h : ∀ i < K, ∀ G : Fin n → Row i, GenX.xin X G = GenX.xin Y G) :
    GenX.gvarsT mat tr X n k = GenX.gvarsT mat tr Y n k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    have hk' : k < K := hk
    simp only [GenX.gvarsT,ih hk'.le,h k hk']

lemma clip_execution (mat : ℕ → Fin M) (tr : ℕ → Bool) (X : GenX.InMap) (K n k : ℕ) (hk : k ≤ K) :
    GenX.gvarsT mat tr (clipInput X K) n k = GenX.gvarsT mat tr X n k :=
  execution_of_xin_eq mat tr (clipInput X K) X K n k hk (fun _ hi G => clip_xin X hi G)

/-- The usable input prefix is measurable under the joint-Borel program assumptions. -/
lemma measurable_clip_padded_with (hB : P.jointBorel K) (n : PosProfile C) (seed : Fin L → Option ℝ) :
    GenX.Meas (clipInput (P.paddedWith v n seed) K) := by
  intro N j
  change Measurable (fun G : Fin N → Row j =>
    if j < K then P.paddedWith v n seed j G else 0)
  by_cases hj : j < K
  · simp only [hj, ite_true]
    refine measurable_pi_iff.2 fun i => ?_
    change Measurable fun G : Fin N → Row j =>
      if i.val < n.1 (P.inputClass j) then
        √((Width n : ℝ) / n.1 (P.normalizer v j)) * P.gate j (G i) (P.scalarsWith n seed G)
      else 0
    split_ifs
    · exact measurable_const.mul ((hB.1.1 j hj).comp
        ((measurable_pi_apply i).prodMk (measurable_window_scalars_with hB n seed N j)))
    · exact measurable_const
  · simp only [hj, ite_false]
    exact measurable_const

lemma measurable_clip_padded (hB : P.jointBorel K) (n : PosProfile C) :
    GenX.Meas (clipInput (P.paddedWith v n (fun _ => none)) K) :=
  measurable_clip_padded_with hB n (fun _ => none)

/-- Measurability of finite-width execution, without imposing conditions on instructions beyond the horizon. -/
lemma measurable_family_run (D : WindowFamily C L) (hB : P.jointBorel K) (hk : k ≤ K) (z : D.Index) :
    Measurable (familyRun (P := P) (v := v) D z k) := by
  let n := D.profile z
  let X : GenX.InMap := P.paddedWith v n (D.seed z)
  let X' : GenX.InMap := clipInput X K
  have hm : GenX.Meas X' := measurable_clip_padded_with (v := v) hB n (D.seed z)
  change Measurable (GenX.gvarsT P.mat P.tr X (Width n) k)
  rw [← clip_execution P.mat P.tr X K (Width n) k hk]
  have he : (fun W => GenX.Fprog P.mat P.tr X' k (GenX.ansR P.mat P.tr X' k W)) =
      GenX.gvarsT P.mat P.tr X' (Width n) k :=
    funext fun W => (GenX.gvarsT_eq_Fprog P.mat P.tr X' W k).1.symm
  rw [← he]
  exact (GenX.measurable_Fprog P.mat P.tr _ hm k).comp
    (GenX.measurable_ansR P.mat P.tr _ hm k)

lemma measurable_window_run (hB : P.jointBorel K) (hk : k ≤ K) (n : PosProfile C) :
    Measurable (P.run v n k) :=
  measurable_family_run (WindowFamily.fixed (L := L) (⊤ : Filter (PosProfile C))) hB hk n

/-- Matrix and innovation spaces agree in law for each deterministic seed, with the same clipped proof. -/
lemma family_resampled_law (D : WindowFamily C L) (hB : P.jointBorel K) (hk : k ≤ K) (z : D.Index) :
    (matsLaw M (Width (D.profile z))).map (familyRun (P := P) (v := v) D z k) =
      (Limits.weightLaw (Width (D.profile z)) k).map (familyResampled (P := P) (v := v) D z) := by
  let X : GenX.InMap := P.paddedWith v (D.profile z) (D.seed z)
  unfold familyRun familyResampled
  rw [← clip_execution P.mat P.tr X K (Width (D.profile z)) k hk,
    ← clip_resampling P.mat P.tr X K (Width (D.profile z)) k hk]
  exact GenX.resampleGen_law P.mat P.tr _ (measurable_clip_padded_with (v := v) hB _ _) k

lemma padded_resampled_law (h : Valid P p q K) (hk : k ≤ K) (n : PosProfile C) :
    (matsLaw M (Width n)).map (P.run v n k) =
      (Limits.weightLaw (Width n) k).map (P.resampled v n) :=
  family_resampled_law (WindowFamily.fixed (L := L) (⊤ : Filter (PosProfile C))) (valid_jointBorel h) hk n

/-- Each surviving rank condition is the membership of a Borel vector in a finite Borel span. -/
lemma measurableSet_family_rankRows (D : WindowFamily C L) (hB : P.jointBorel K) (hk : k ≤ K) (z : D.Index) :
    MeasurableSet {G : Fin (Width (D.profile z)) → Row k |
      familyRankRows (P := P) (p := p) (v := v) D z G} := by
  classical
  let n := D.profile z
  let X : GenX.InMap := P.paddedWith v n (D.seed z)
  have hX : GenX.Meas (clipInput X K) := measurable_clip_padded_with (v := v) hB n (D.seed z)
  have hm (a : ℕ) (ha : a < K) :
      Measurable fun G : Fin (Width n) → Row k => GenX.xin X G a := by
    unfold GenX.xin
    split_ifs with hak
    · have hm := hX (Width n) a
      change Measurable (fun G : Fin (Width n) → Row a => if a < K then X a G else 0) at hm
      simp only [ha, ite_true] at hm
      exact hm.comp (measurable_pi_iff.2 fun i =>
        (GenX.measurable_restrRow hak).comp (measurable_pi_apply i))
    · exact measurable_const
  have he : {G : Fin (Width n) → Row k | familyRankRows (P := P) (p := p) (v := v) D z G} =
      ⋂ j : Fin k, {G | P.pivot p j = 0 →
        GenX.xin X G j.val ∈ LinearMap.range (spanSum fun a : ↑(P.keep p j (cls P.mat P.tr j)) =>
          GenX.xin X G a.val)} := by
    ext G
    simp only [Set.mem_setOf_eq, Set.mem_iInter]
    constructor
    · intro hG j hz
      obtain ⟨b, hb⟩ := hG j j.isLt hz
      refine ⟨fun a => b a.val, ?_⟩
      change (∑ a : ↑(P.keep p j (cls P.mat P.tr j)), b a.val • GenX.xin X G a.val) = _
      rw [Finset.sum_coe_sort (P.keep p j (cls P.mat P.tr j))
        (fun a => b a • GenX.xin X G a)]
      exact hb.symm
    · intro hG j hj hz
      let T := P.keep p j (cls P.mat P.tr j)
      obtain ⟨b, hb⟩ := hG ⟨j, hj⟩ hz
      refine ⟨fun a => if ha : a ∈ T then b ⟨a, ha⟩ else 0, hb.symm.trans ?_⟩
      change (∑ a : ↑T, b a • GenX.xin X G a.val) =
        ∑ a ∈ T, (if ha : a ∈ T then b ⟨a, ha⟩ else 0) • GenX.xin X G a
      rw [← Finset.sum_coe_sort T]
      exact Finset.sum_congr rfl fun a _ => by simp [a.property]
  rw [he]
  refine MeasurableSet.iInter fun j => ?_
  by_cases hz : P.pivot p j = 0
  · simp only [hz, true_implies]
    apply measurableSet_mem_spanSum_range
    · intro a
      have ha := (mem_retained_iff.1 a.property).1
      exact hm a.val (ha.trans (j.isLt.trans_le hk))
    · exact hm j (j.isLt.trans_le hk)
  · simp [hz]

lemma measurableSet_window_rankRows (hB : P.jointBorel K) (hk : k ≤ K) (n : PosProfile C) :
    MeasurableSet {G : Fin (Width n) → Row k | rankRows P v p n G} :=
  measurableSet_family_rankRows (WindowFamily.fixed (L := L) (⊤ : Filter (PosProfile C))) hB hk n

/-- Terminal row rates with the same reference law and family of runs as the invariant. -/
def FamilyTerminalRows (D : WindowFamily C L) (q : StagePolicy L) (c : C) (f : Row k × Row L → ℝ) : Prop :=
  ∀ ε > (0 : ℝ), familyResRate D (fun z => familyRestrict (P := P) (p := p) (v := v) D q z k ∩
    {E | ε ≤ |winAvg ((D.profile z).1 c) (fun i =>
      let G := familyResampled (P := P) (v := v) D z E
      f (P.mask c (G i), P.scalarsWith (D.profile z) (D.seed z) G)) -
        P.realLimit p c f|})

lemma fixed_window_rate_algebra : WindowRateAlgebra (WindowFamily.fixed (L := L) F) := by
  constructor
  · intro a b hab hb s
    obtain ⟨A,hA,ht⟩ := hb s
    exact ⟨A,hA,ht.mono fun n hn => (hab n).trans hn⟩
  · intro a b ha hb s
    obtain ⟨A,hA,ht⟩ := ha s
    obtain ⟨B,hB,ht'⟩ := hb s
    refine ⟨A+B,ENNReal.add_ne_top.2 ⟨hA,hB⟩,?_⟩
    filter_upwards [ht,ht'] with n h1 h2
    exact (add_le_add h1 h2).trans_eq ENNReal.add_div.symm
  · intro s
    exact ⟨0,ENNReal.zero_ne_top,Filter.Eventually.of_forall fun _ => bot_le⟩

end TensorEngine.BorelFeedback.VarDim
