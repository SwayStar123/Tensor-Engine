/- Realizing the input columns from ordinary rectangular tables. All laws are conditional
   on fixed data independent of the program draws. -/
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

/-- A deterministic representative of the tape's vector blocks. Only the normalized row
    sum of such a block is read. All other matrix entries are unchanged. -/
def pack (W : Idx (p.matrices μ) n → ℝ) : Idx (p.matrices μ) n → ℝ := fun (m, i, j) =>
  if m.val < p.mats.length then W (m,i,j) else
  match p.vecs[m.val - p.mats.length]? with
  | none => W (m,i,j)
  | some q => match port c q with
    | none => W (m,i,j)
    | some u => (μ.feature u).score (fun k => μ.table q i k) / Real.sqrt n

variable {c p μ}

theorem vector (hn : 0 < n) (W : Idx (p.matrices μ) n → ℝ) {q u : String}
    (hu : port c q = some u) (hv : q ∈ p.vecs) (hz : p.zeroVec (p.vecs.idxOf q) = false) (i : Fin n) :
    p.vector p.zeroVec (model c p μ) (pack c p μ W) q i =
      (μ.feature u).score (fun j => μ.table q i j) := by
  have ha : p.vecs.idxOf q < p.vecs.length + (model c p μ).dOut :=
    (List.idxOf_lt_length_iff.mpr hv).trans_le (Nat.le_add_right _ _)
  unfold Prog.vector
  rw [ite_eq_left hv, Prog.exec_vec (p := p) (z := p.zeroVec) (model c p μ) (pack c p μ W) ha hz i, Ops.linear_apply]
  have hnot : ¬ p.mats.length + p.vecs.idxOf q < p.mats.length := by omega
  simp only [blk, pack, hnot, ite_false, Nat.add_sub_cancel_left, List.getElem?_idxOf hv,
    hu, mul_one, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hp : Real.sqrt n ≠ 0 := (Real.sqrt_pos.mpr (by exact_mod_cast hn : (0 : ℝ) < n)).ne'
  field_simp
  rw [Real.sq_sqrt (by positivity : (0 : ℝ) ≤ n)]
  exact mul_comm _ _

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
