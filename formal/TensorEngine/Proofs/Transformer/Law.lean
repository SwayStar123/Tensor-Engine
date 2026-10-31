/- The network's iid law for the transformer (task 44, T5): limits of program-array observables hold under
   `law c = stdG (Ent c n)`, the network's own N(0, 1) entries.

   * `readOff`: the network's entries read from the program's array (embedding columns and readout rows are the IR's
     Gaussian columns, matrices are blocks) push the array law forward to `law c` (`map_readOff`: normalised sums over
     disjoint coordinate sets, `Blocks.map_sel_sum_var`), and have a linear measurable section `back` (`readOff_back`).
   * `cvP_of_toConst`: a program-array limit of an observable of the network read from the array holds under `law c`
     (the observable is measurable as the program-side observable composed with `back`, then `tendsto_of_map_eq`). -/
import TensorEngine.Proofs.NetLaw.Transport
import TensorEngine.Proofs.Transformer.ExecEq
import TensorEngine.Proofs.Transformer.Statement

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.Transformer

open AdamNet GenX

variable (c : Cfg) (T : ℕ)

/-! ### The network's entries read from the program's array -/

/-- The network's entries read from the program's array: embedding columns and readout rows are the IR's Gaussian
    columns, the matrices are blocks. -/
def readOff (n : ℕ) (Ws : Idx ((tfNet c).nMat T) n → ℝ) : Ent c n → ℝ
  | .inl (i, a) => (tfNet c).g0 T Ws (.emb a) i
  | .inr (.inl (m, i, j)) => (tfNet c).W0 T Ws m i j
  | .inr (.inr (o, i)) => (tfNet c).g0 T Ws (.rd o) i

lemma initW_readOff {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) : initW (readOff c T n Ws) = irW c T Ws := rfl

lemma netW_readOff {n : ℕ} (Ws : Idx ((tfNet c).nMat T) n → ℝ) (t : ℕ) :
    netW (readOff c T n Ws) t = runW c T Ws t := rfl

lemma measurable_readOff (n : ℕ) : Measurable (readOff c T n) := by
  refine measurable_pi_iff.2 fun k => ?_
  rcases k with ⟨i, a⟩ | ⟨m, i, j⟩ | ⟨o, i⟩
  · exact (measurable_pi_apply i).comp (measurable_gaussianColumn _)
  · exact measurable_pi_apply _
  · exact (measurable_pi_apply i).comp (measurable_gaussianColumn _)

/-- Row i of block b of the array. -/
def rowSel {M n : ℕ} (b : Fin M) (i : Fin n) : Finset (Idx M n) :=
  univ.map ⟨fun l => (b, i, l), fun _ _ h => (Prod.mk.inj (Prod.mk.inj h).2).2⟩

lemma mem_rowSel {M n : ℕ} {b : Fin M} {i : Fin n} {x : Idx M n} : x ∈ rowSel b i ↔ x.1 = b ∧ x.2.1 = i := by
  obtain ⟨x1, x2, x3⟩ := x
  simp only [rowSel, Finset.mem_map, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨_, h⟩
    cases h
    exact ⟨rfl, rfl⟩
  · rintro ⟨h1, h2⟩
    subst h1 h2
    exact ⟨x3, rfl⟩

lemma card_rowSel {M n : ℕ} (b : Fin M) (i : Fin n) : (rowSel b i).card = n := by
  simp [rowSel]

/-- The coordinates of the array that each network entry sums. -/
def entSel (n : ℕ) : Ent c n → Finset (Idx ((tfNet c).nMat T) n)
  | .inl (i, a) => rowSel ((tfNet c).freshIdx T ((tfNet c).vslot (.emb a))) i
  | .inr (.inl (m, i, j)) => {((tfNet c).matIdx T m, i, j)}
  | .inr (.inr (o, i)) => rowSel ((tfNet c).freshIdx T ((tfNet c).vslot (.rd o))) i

lemma entSel_card_pos {n : ℕ} (hn : 0 < n) (k : Ent c n) : 0 < (entSel c T n k).card := by
  rcases k with ⟨i, a⟩ | ⟨m, i, j⟩ | ⟨o, i⟩ <;> simp [entSel, card_rowSel, hn]

lemma entSel_disjoint {n : ℕ} (k k' : Ent c n) (hk : k ≠ k') : Disjoint (entSel c T n k) (entSel c T n k') := by
  have hF : ∀ v v' : Vec c.L c.d c.O,
      (tfNet c).freshIdx T ((tfNet c).vslot v) = (tfNet c).freshIdx T ((tfNet c).vslot v') → v = v' :=
    fun v v' h => Net.freshIdx_vslot_inj h
  rw [Finset.disjoint_left]
  rintro ⟨x1, x2, x3⟩ h h'
  rcases k with ⟨i, a⟩ | ⟨m, i, j⟩ | ⟨o, i⟩ <;> rcases k' with ⟨i', a'⟩ | ⟨m', i', j'⟩ | ⟨o', i'⟩ <;>
    simp only [entSel, mem_rowSel, Finset.mem_singleton, Prod.mk.injEq] at h h'
  · exact hk (by rw [← h.2, ← h'.2, Vec.emb.inj (hF _ _ (h.1.symm.trans h'.1))])
  · exact Net.matIdx_ne_freshIdx m' _ (h'.1.symm.trans h.1)
  · exact absurd (hF _ _ (h.1.symm.trans h'.1)) (by simp)
  · exact Net.matIdx_ne_freshIdx m _ (h.1.symm.trans h'.1)
  · exact hk (by rw [← h.2.1, ← h.2.2, ← h'.2.1, ← h'.2.2, Net.matIdx_inj (h.1.symm.trans h'.1)])
  · exact Net.matIdx_ne_freshIdx m _ (h.1.symm.trans h'.1)
  · exact absurd (hF _ _ (h.1.symm.trans h'.1)) (by simp)
  · exact Net.matIdx_ne_freshIdx m' _ (h'.1.symm.trans h.1)
  · exact hk (by rw [← h.2, ← h'.2, Vec.rd.inj (hF _ _ (h.1.symm.trans h'.1))])

lemma readOff_eq (n : ℕ) (Ws : Idx ((tfNet c).nMat T) n → ℝ) (k : Ent c n) :
    readOff c T n Ws k = (∑ a ∈ entSel c T n k, Ws a) / Real.sqrt (entSel c T n k).card := by
  rcases k with ⟨i, a⟩ | ⟨m, i, j⟩ | ⟨o, i⟩
  · simp [readOff, entSel, Net.g0, rowSel, blk, div_eq_mul_inv]
    exact Or.inl rfl
  · simp [readOff, entSel, Net.W0, blk]
  · simp [readOff, entSel, Net.g0, rowSel, blk, div_eq_mul_inv]
    exact Or.inl rfl

/-- **The read-off of the program's array has the network's iid law.** -/
theorem map_readOff (n : ℕ) : (matsLaw ((tfNet c).nMat T) n).map (readOff c T n) = law c n := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · have : IsProbabilityMeasure (law c 0) := by
      unfold law
      infer_instance
    exact probMeasure_eq_of_subsingleton _ _
  have e : readOff c T n = fun (x : Idx ((tfNet c).nMat T) n → ℝ) k =>
      (∑ a ∈ entSel c T n k, x a) / Real.sqrt (entSel c T n k).card :=
    funext fun Ws => funext fun k => readOff_eq c T n Ws k
  rw [e]
  exact Blocks.map_sel_sum_var (entSel c T n) (entSel_card_pos c T hn) (entSel_disjoint c T)

/-! ### A linear section of the read-off -/

/-- The linear section of `readOff`: entry k spreads θ_k / √|sel k| over its coordinates. -/
def back (n : ℕ) (θ : Ent c n → ℝ) : Idx ((tfNet c).nMat T) n → ℝ := fun a =>
  ∑ k, if a ∈ entSel c T n k then θ k / Real.sqrt (entSel c T n k).card else 0

lemma measurable_back (n : ℕ) : Measurable (back c T n) := by
  refine measurable_pi_iff.2 fun a => Finset.measurable_sum _ fun k _ => ?_
  by_cases h : a ∈ entSel c T n k
  · simp only [h, ↓reduceIte]
    exact (measurable_pi_apply k).div_const _
  · simp only [h, ↓reduceIte]
    exact measurable_const

lemma readOff_back (n : ℕ) (θ : Ent c n → ℝ) : readOff c T n (back c T n θ) = θ := by
  rcases Nat.eq_zero_or_pos n with rfl | hn
  · funext k
    rcases k with ⟨i, a⟩ | ⟨m, i, j⟩ | ⟨o, i⟩ <;> exact i.elim0
  funext k
  have hpos := entSel_card_pos c T hn k
  have hb : ∀ a ∈ entSel c T n k, back c T n θ a = θ k / Real.sqrt (entSel c T n k).card := fun a ha => by
    refine (Finset.sum_eq_single k (fun k' _ hk' => ?_) (fun h => absurd (Finset.mem_univ k) h)).trans
      (by simp only [ha, ↓reduceIte])
    simp only [Finset.disjoint_left.1 (entSel_disjoint c T k k' hk'.symm) ha, ↓reduceIte]
  rw [readOff_eq, Finset.sum_congr rfl hb, Finset.sum_const, nsmul_eq_mul]
  have hs : Real.sqrt (entSel c T n k).card ≠ 0 := (Real.sqrt_pos.2 (Nat.cast_pos.2 hpos)).ne'
  have hsq := Real.mul_self_sqrt (Nat.cast_nonneg (entSel c T n k).card)
  field_simp
  rw [Real.sq_sqrt (Nat.cast_nonneg _)]
  ring

/-- **Transport to the network's law.** A program-array limit of a measurable observable of the network read from the
    array holds under the network's own iid law `law c`: the observable is the program-side one composed with `back`,
    hence measurable, and `readOff` pushes the array law forward to `law c`. -/
theorem cvP_of_toConst {Φ : (n : ℕ) → (Idx ((tfNet c).nMat T) n → ℝ) → ℝ} (hΦ : ∀ n, Measurable (Φ n))
    {F : (n : ℕ) → (Ent c n → ℝ) → ℝ} (hF : ∀ n Ws, F n (readOff c T n Ws) = Φ n Ws) {a : ℝ}
    (h : InProb.ToConst Φ a) : CvP (law c) F a := by
  have hFb : ∀ n θ, F n θ = Φ n (back c T n θ) := fun n θ => by rw [← hF, readOff_back]
  have hm : ∀ n, Measurable (F n) := fun n => by
    rw [show F n = Φ n ∘ back c T n from funext (hFb n)]
    exact (hΦ n).comp (measurable_back c T n)
  refine tendsto_of_map_eq (measurable_readOff c T) (map_readOff c T) F hm fun ε hε => ?_
  simpa only [hF] using h ε hε

end TensorEngine.Programs.Transformer
