/- Realizing the input columns from ordinary rectangular tables. All laws are conditional
   on fixed data independent of the program draws. -/
import TensorEngine.Proofs.Core.NetsorCompletion
import TensorEngine.Proofs.Core.NetsorTermFwd

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Rules Cert TensorEngine.Programs
open _root_.TensorEngine.Core.Term (Valued Coord)
open MeasureTheory ProbabilityTheory

namespace Feature

variable (x : Feature)

def scale : ℝ := Real.sqrt (∑ j ∈ Finset.range x.dim, x.value j ^ 2)

theorem scale_pos : 0 < x.scale :=
  Real.sqrt_pos.mpr (lt_of_le_of_ne (Finset.sum_nonneg fun _ _ => sq_nonneg _) x.nonzero.symm)

def score (a : Fin x.dim → ℝ) : ℝ := (∑ j : Fin x.dim, a j * x.value j) / x.scale

theorem standard :
    (stdG (Fin x.dim)).map x.score = gaussianReal 0 1 := by
  have he : x.score = (fun z => z / x.scale) ∘
      (fun a : Fin x.dim → ℝ => ∑ j : Fin x.dim, a j * x.value j) := rfl
  rw [he, ← Measure.map_map (by fun_prop) (by fun_prop), stdG, x.gaussian,
    Measure.map_map (by fun_prop) (by fun_prop)]
  have hid : (fun z => z / x.scale) ∘ (fun z => x.scale * z) = id := by
    funext z
    exact mul_div_cancel_left₀ z x.scale_pos.ne'
  unfold scale at hid ⊢
  rw [hid, Measure.map_id]

/-- Joint law, also for several input layers of different dimensions. The index ranges
    over independent parameter rows, not over uses of a shared table. -/
theorem joint {ι : Type} [Fintype ι] (xs : ι → Feature) :
    (Measure.pi fun i => stdG (Fin (xs i).dim)).map
      (fun a i => (xs i).score (a i)) = stdG ι := by
  rw [Measure.pi_map_pi (f := fun i => (xs i).score) (fun i => by
    unfold score
    exact Measurable.aemeasurable (by fun_prop))]
  simp only [standard]
  rfl

/-- The normalized table at its actual projected draw is the original row, in the
    original scale, coordinate for coordinate. -/
theorem unscale (a : ℕ → ℝ) (κ s : ℝ) (j : ℕ) :
    κ * x.scale * s * x.row (fun k => a k / x.scale) (x.score fun k => a k) j = κ * s * a j := by
  have hs : x.score (fun k => a k) =
      ∑ k ∈ Finset.range x.dim, x.value k * (a k / x.scale) := by
    rw [score, Fin.sum_univ_eq_sum_range (fun k => a k * x.value k), Finset.sum_div]
    exact Finset.sum_congr rfl fun k _ => by rw [← mul_div_assoc, mul_comm (x.value k)]
  rw [hs, reconstruct]
  have h := x.scale_pos.ne'
  field_simp

end Feature

namespace Projection

variable (c : Cert) (p : Prog) (μ : Model) {n : ℕ}

/-- Only a parameter reading an external vector has an input scale. -/
def port (q : String) : Option String := (c.ops.find? (·.param == some q)).bind (source c)

def gain (q : String) : ℝ := (port c q).elim 1 (fun u => (μ.feature u).scale)

def model : Model :=
  { μ with κ := fun k => μ.κ k * (p.params[k]?).elim 1 (gain c μ)
           table := fun q i j => μ.table q i j / gain c μ q }

theorem nonzero (hκ : ∀ k < p.params.length, μ.κ k ≠ 0) :
    ∀ k < p.params.length, (model c p μ).κ k ≠ 0 := by
  intro k hk
  apply mul_ne_zero (hκ k hk)
  rw [List.getElem?_eq_getElem hk]
  simp only [Option.elim, gain]
  split
  · exact (Feature.scale_pos _).ne'
  · exact one_ne_zero

/-- Only the first occurrence of a registered vector is read; an inactive block
    retains its original independent draw. -/
def slot (k : ℕ) : Option (String × String) := do
  let q ← p.vecs[k - p.mats.length]?
  guard (k = p.mats.length + p.vecs.idxOf q)
  return (q, ← port c q)

theorem slot_index {k : ℕ} {q u : String} (h : slot c p k = some (q,u)) :
    k = p.mats.length + p.vecs.idxOf q := by
  unfold slot at h
  cases hq : p.vecs[k - p.mats.length]? with
  | none => simp [hq] at h
  | some r =>
    rw [hq] at h
    by_cases hk : k = p.mats.length + p.vecs.idxOf r
    · cases hu : port c r <;> simp [hu, hk] at h
      rw [h.1] at hk
      exact hk
    · simp [hk] at h

def active {M : ℕ} (m : Fin M) := (slot c p m).isSome

/-- The extra draw for each input row is its normalized score. Refreshed rows retain
    the independent orthogonal part of the auxiliary matrix, not just its row sum. -/
def load (W : Idx (p.matrices μ) n → ℝ) : Completion.Draw (p.matrices μ) n → ℝ :=
  Sum.elim W fun (m, i) => match slot c p m with
    | none => 0
    | some (q,u) => (μ.feature u).score (fun k => μ.table q i k)

def pack (W : Idx (p.matrices μ) n → ℝ) : Idx (p.matrices μ) n → ℝ :=
  Completion.complete (active c p) (load c p μ W)

/-- The independent raw coordinates: a whole rectangular row for each projected score,
    one standard normal for each tape entry (and unused padding). -/
def direction : Completion.Draw (p.matrices μ) n → Feature
  | .inl _ => ⟨1, fun _ => 1, by simp⟩
  | .inr (m, _) => match slot c p m with
    | some (_, u) => μ.feature u
    | none => ⟨1, fun _ => 1, by simp⟩

abbrev Sample (n : ℕ) := (a : Completion.Draw (p.matrices μ) n) → Fin (direction c p μ a).dim → ℝ

def sampled (a : Sample c p μ n) : Model :=
  { μ with table := fun q i j =>
      let k := p.mats.length + p.vecs.idxOf q
      if h : k < p.matrices μ ∧ i < n then coord (a (.inr (⟨k, h.1⟩, ⟨i, h.2⟩))) j else 0 }

def aux (a : Sample c p μ n) (i : Idx (p.matrices μ) n) : ℝ :=
  (direction c p μ (.inl i)).score (a (.inl i))

private theorem sampled_row (a : Sample c p μ n) (m : Fin (p.matrices μ)) (i : Fin n)
    (q u : String) (h : slot c p m = some (q, u)) :
    (μ.feature u).score (fun j => (sampled c p μ a).table q i j) =
      (direction c p μ (.inr (m,i))).score (a (.inr (m,i))) := by
  have he : direction c p μ (.inr (m,i)) = μ.feature u := by simp [direction, h]
  have hid {x y : Feature} (hx : x = y) (r : Fin x.dim → ℝ) :
      y.score (fun j => coord r j) = x.score r := by
    subst y
    congr 1
    funext j
    simp [coord]
  refine Eq.trans ?_ (hid he _)
  congr 1
  funext j
  have hm := slot_index c p h
  have hlt : p.mats.length + p.vecs.idxOf q < p.matrices μ := hm ▸ m.isLt
  simp only [sampled, dite_true, hlt, i.isLt, and_self]
  have hidx : (⟨p.mats.length + p.vecs.idxOf q, hlt⟩ : Fin (p.matrices μ)) = m := Fin.ext hm.symm
  rw [hidx]

theorem pack_eq (a : Sample c p μ n) :
    pack c p (sampled c p μ a) (aux c p μ a) =
      Completion.complete (active c p) (fun i => (direction c p μ i).score (a i)) := by
  funext x
  obtain ⟨m, i, j⟩ := x
  let L := load c p (sampled c p μ a) (aux c p μ a)
  change Completion.complete (active c p) (L : Completion.Draw (p.matrices μ) n → ℝ) (m,i,j) = _
  cases h : slot c p m with
  | none =>
    simp only [Completion.complete, LinearMap.coe_mk, AddHom.coe_mk, active, h, Option.isSome_none,
      Bool.false_eq_true, ite_false]
    rfl
  | some v =>
    obtain ⟨q,u⟩ := v
    have hr : L (.inr (m,i)) = (direction c p μ (.inr (m,i))).score (a (.inr (m,i))) := by
      change (match slot c p m with
        | none => (0 : ℝ)
        | some (r,s) => (μ.feature s).score fun k => (sampled c p μ a).table r i k) = _
      rw [h]
      exact sampled_row c p μ a m i q u h
    simp only [Completion.complete, LinearMap.coe_mk, AddHom.coe_mk, hr]
    rfl

/-- Joint law of the *whole* packed tape under the original independent tables and
    auxiliary entries. Thus the same `matsLaw` drives all the limit and gauge observables. -/
theorem pack_law (hn : 0 < n) :
    (Measure.pi fun i => stdG (Fin (direction (n := n) c p μ i).dim)).map
      (fun a => pack c p (sampled c p μ a) (aux c p μ a)) = matsLaw (p.matrices μ) n := by
  simp_rw [pack_eq]
  change Measure.map ((⇑(Completion.complete (active c p))) ∘
    (fun a : Sample c p μ n => fun i => (direction c p μ i).score (a i))) _ = _
  have hm : Measurable (fun a : Sample c p μ n => fun i => (direction c p μ i).score (a i)) := by
    unfold Feature.score
    fun_prop
  rw [← Measure.map_map (LinearMap.continuous_of_finiteDimensional _).measurable hm, Feature.joint,
    Completion.law _ hn]

/-- The table is used to interpret the network, never read by the tape itself. -/
private theorem eval_table (T : String → ℕ → ℕ → ℝ) :
    Term.eval {μ with table := T} = Term.eval μ := by
  funext u m r e
  induction e generalizing u r <;> simp only [Term.eval, *]

private theorem val_table (T : String → ℕ → ℕ → ℝ) (W : Idx (p.matrices μ) n → ℝ) :
    p.val p.zeroVec {μ with table := T} W = p.val p.zeroVec μ W := by
  have hd : p.denote p.zeroVec {μ with table := T} = p.denote p.zeroVec μ := by
    simp only [Prog.denote, Tape.denote, eval_table]
    rfl
  have hM : p.moments p.zeroVec {μ with table := T} W = p.moments p.zeroVec μ W := by
    funext j
    simp only [Prog.moments, hd]
    rfl
  funext u b i
  simp only [Prog.val, Prog.rowMap, Prog.exec, hM, hd, eval_table]
  rfl

/-- Every measurable observation of the forward and gradient rows of the actual
    tables has its fixed-model law, jointly, at any fixed gauge. -/
theorem rows_law (hn : 0 < n) (y : ℕ → ℝ) {β : Type} [MeasurableSpace β]
    (F : (String → Bool → Fin n → ℝ) → β)
    (hm : Measurable (fun W => F (p.val p.zeroVec (modelAt c p (model c p μ) y n) W))) :
    (Measure.pi fun i => stdG (Fin (direction (n := n) c p μ i).dim)).map
      (fun a => F (p.val p.zeroVec (modelAt c p (model c p (sampled c p μ a)) y n)
        (pack c p (sampled c p μ a) (aux c p μ a)))) =
    (matsLaw (p.matrices μ) n).map (fun W => F (p.val p.zeroVec (modelAt c p (model c p μ) y n) W)) := by
  let draw : Sample c p μ n → Idx (p.matrices μ) n → ℝ := fun a => pack c p (sampled c p μ a) (aux c p μ a)
  have hd : Measurable draw := by
    unfold draw
    simp_rw [pack_eq]
    exact (LinearMap.continuous_of_finiteDimensional _).measurable.comp
      (show Measurable (fun a : Sample c p μ n => fun i => (direction c p μ i).score (a i)) by
        unfold Feature.score
        fun_prop)
  have hp := pack_law c p μ hn
  change Measure.map draw _ = _ at hp
  rw [← hp]
  erw [Measure.map_map hm hd]
  congr 1
  funext a
  exact congrArg F (val_table p (modelAt c p (model c p μ) y n)
    (model c p (sampled c p μ a)).table (draw a))

variable {c p μ}

theorem vector (hn : 0 < n) (W : Idx (p.matrices μ) n → ℝ) {q u : String}
    (hu : port c q = some u) (hv : q ∈ p.vecs) (hz : p.zeroVec (p.vecs.idxOf q) = false) (i : Fin n) :
    p.vector p.zeroVec (model c p μ) (pack c p μ W) q i =
      (μ.feature u).score (fun j => μ.table q i j) := by
  have ha : p.vecs.idxOf q < p.vecs.length + (model c p μ).dOut :=
    (List.idxOf_lt_length_iff.mpr hv).trans_le (Nat.le_add_right _ _)
  unfold Prog.vector
  rw [ite_eq_left hv, Prog.exec_vec (p := p) (z := p.zeroVec) (model c p μ) (pack c p μ W) ha hz i, Ops.linear_apply]
  let m : Fin (p.matrices μ) := ⟨_, p.vec_lt μ ha⟩
  have hs : slot c p m = some (q,u) := by
    simp [m, slot, List.getElem?_idxOf hv, hu]
  have hac : active c p m = true := by simp [active, hs]
  simp only [blk, pack, mul_one]
  refine (Completion.read (active c p) hn (load c p μ W) m hac i).trans ?_
  simp [load, hs]

/-- Every input table entry, including columns not selected by a lookup, is realized at
    the original base constant. The remaining gauge factor is unchanged. -/
theorem entry (hn : 0 < n) (W : Idx (p.matrices μ) n → ℝ) (y : ℕ → ℝ)
    {g : GOp} {t : Valued} {q u : String} {w f : ℕ}
    (hq : g.param = some q) (hlaw : Protocol.str g.fields "law" "-" = "gaussian")
    (hu : source c g = some u) (hport : port c q = some u)
    (hw : axAt c g t w = some Ax.width) (hf : axAt c g t f = some Ax.fixed)
    (hk : q ∈ p.params) (hv : q ∈ p.vecs) (hz : p.zeroVec (p.vecs.idxOf q) = false)
    (i : Fin n) (j : ℕ) :
    paramAt c p (model c p μ) y (pack c p μ W) g t [w, f] [i, j] =
      μ.κ (p.params.idxOf q) * (n : ℝ) ^ sigmaAt c y q * μ.table q i j := by
  have he := vector hn W hport hv hz i
  simp [paramAt, hq, hw, hf, hlaw, featureOf, hu, coord, he]
  simp [model, gain, hport, List.getElem?_idxOf hk, Feature.unscale]

/-- Every checked input contraction has its own registered scale and nonzero vector block. -/
theorem registered {C : Ctx} {ls args : List ℕ} {lf f : ℕ} {cl : Cls} {q : String}
    (hq : C.g.param = some q)
    (h : C.einSel (Entries.lookup p) ls args lf f = .ok cl) :
    C.law = "gaussian" ∧ q ∈ p.params ∧ q ∈ p.vecs ∧ p.zeroVec (p.vecs.idxOf q) = false := by
  unfold Ctx.einSel at h
  simp only [liftE_except, Ctx.param, hq, Option.elim, bind, Except.bind, pure, Except.pure] at h
  split at h <;> try contradiction
  rename_i hL
  split at h <;> try contradiction
  split at h <;> try contradiction
  split at h <;> try contradiction
  split at h <;> try contradiction
  rename_i k hk
  split at h <;> try contradiction
  rename_i j hj
  obtain ⟨hv, hz⟩ := lookup_vec hj
  obtain ⟨hidx, hm⟩ := idxIn_idxOf hv
  exact ⟨by simpa using hL, (idxIn_idxOf hk).2, hm, by rw [hidx, zeroVec_idx hv, hz]⟩

end Projection

end TensorEngine.Core.Netsor
