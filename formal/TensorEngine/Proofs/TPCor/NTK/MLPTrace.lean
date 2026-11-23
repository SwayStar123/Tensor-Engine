import Mathlib.Analysis.Calculus.FDeriv.Pow
import TensorEngine.Proofs.Blocks.Iid
import TensorEngine.Proofs.CLT.GramSingle
import TensorEngine.Proofs.Programs.Rate.Fourth
import TensorEngine.Proofs.Programs.Training.Step
import TensorEngine.Proofs.TPCor.NTK.Initialization
import TensorEngine.Proofs.TPCor.NTK.MLPModel
import TensorEngine.Proofs.Programs.Initial.Law
import TensorEngine.Proofs.Programs.K4
import TensorEngine.Proofs.Programs.Measurable.PLLimit
import TensorEngine.Proofs.Programs.Gauss
import TensorEngine.Proofs.Programs.General.Algebra

open MeasureTheory ProbabilityTheory
open scoped MatrixOrder Matrix

noncomputable section

namespace TensorEngine.TPCor.NTK.MLP

open Programs
open Programs.NoRank.Initial (Draw)

variable {d b : ℕ} (L : ℕ) (x : Fin b → Fin d → ℝ)

abbrev seeds (L d : ℕ) := d + L + 2

/-- The seed and physical matrix slots give exactly the trained parameters, also at L = 0. -/
def unpack {n : ℕ} (q : Draw L (seeds L d) n) : Param L d n → ℝ
  | .inl (i,j) => q.1 i ⟨j, by
      unfold seeds
      omega⟩
  | .inr (.inl (m,i,j)) => q.2 (m,i,j)
  | .inr (.inr (.inl (s,i))) => q.1 i ⟨d + s, by
      unfold seeds
      omega⟩
  | .inr (.inr (.inr i)) => q.1 i (Fin.last (d + L + 1))

def preRead {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  eg u (d + j) + if j = 0 then Training.hinit (x a) (fun i => eg u i)
    else eg u (seeds L d + (j - 1) * b + a)

def upstreamRead {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  if j = L then eg u (d + L + 1) else eg u (seeds L d + L * b + (L - 1 - j) * b + a)

def activationRead (φ : ℝ → ℝ) {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  φ (preRead L x j a u)

def adjointRead (Dφ : ℝ → ℝ) {k : ℕ} (j : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) : ℝ :=
  Dφ (preRead L x j a u) * upstreamRead L j a u

def layerIndex (b t : ℕ) := if t < L * b then t / b else L - 1 - (t - L * b) / b

def gate (φ Dφ : ℝ → ℝ) (t : ℕ) (u : Fin (seeds L d + t) → ℝ) : ℝ :=
  if ha : t % b < b then
    let a : Fin b := ⟨t % b, ha⟩
    let j := layerIndex L b t
    if t < L * b then activationRead L x φ j a u
    else if t < 2 * (L * b) then adjointRead L x Dφ (j + 1) a u
    else 0
  else 0

variable {φ Dφ : ℝ → ℝ} (h : Activation φ Dφ)

open Programs.Measurable (PolyBounded polyBounded_eg measurable_eg)

/-- Scalar polynomial growth is preserved by substituting a polynomially bounded read. -/
private theorem polyBounded_scalar_comp {k : ℕ} {f : ℝ → ℝ} {g : (Fin k → ℝ) → ℝ}
    (hf : ∃ (A : ℝ) (p : ℕ), ∀ z, |f z| ≤ A * (1 + |z|) ^ p)
    (hg : PolyBounded g) : PolyBounded (fun u => f (g u)) := by
  obtain ⟨A, p, hA⟩ := hf
  obtain ⟨B, _, q, hB⟩ := hg.exists_nonneg
  have hA₀ : 0 ≤ A := (abs_nonneg (f 0)).trans (by simpa using hA 0)
  refine ⟨A * (1 + B) ^ p, q * p, fun u => ?_⟩
  have hbase : (1 : ℝ) ≤ (1 + ‖u‖) ^ q :=
    one_le_pow₀ (le_add_of_nonneg_right (norm_nonneg u))
  have hsub : 1 + |g u| ≤ (1 + B) * (1 + ‖u‖) ^ q := calc
    _ ≤ (1 + ‖u‖) ^ q + B * (1 + ‖u‖) ^ q := add_le_add hbase (hB u)
    _ = _ := by rw [add_mul, one_mul]
  calc
    |f (g u)| ≤ A * (1 + |g u|) ^ p := hA (g u)
    _ ≤ A * ((1 + B) * (1 + ‖u‖) ^ q) ^ p :=
      mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) hsub p) hA₀
    _ = _ := by rw [mul_pow, ← pow_mul, ← mul_assoc]

include h in
theorem gate_regular (t : ℕ) :
    let regular := fun f : (Fin (seeds L d + t) → ℝ) → ℝ => Measurable f ∧ Programs.Measurable.PolyBounded f
    regular (gate L x φ Dφ t) ∧ ∀ j ≤ L, ∀ a : Fin b,
      regular (activationRead L x φ j a) ∧ regular (adjointRead L x Dφ j a) := by
  dsimp only
  obtain ⟨_, _, hpl⟩ := h.regular
  let single : ℝ → Fin 1 → ℝ := fun z _ => z
  have hmφ : Measurable φ :=
    (hpl.continuous.comp (show Continuous single from continuous_pi fun _ => continuous_id)).measurable
  have hbφ : ∃ (A : ℝ) (p : ℕ), ∀ z, |φ z| ≤ A * (1 + |z|) ^ p := by
    obtain ⟨A, hA, p, hp⟩ := (PolyBounded.of_pseudoLipschitz hpl).exists_nonneg
    refine ⟨A, p, fun z => ?_⟩
    have hn : ‖single z‖ ≤ |z| :=
      (pi_norm_le_iff_of_nonneg (abs_nonneg z)).2 fun _ => (Real.norm_eq_abs z).le
    exact (hp (single z)).trans
      (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (add_le_add le_rfl hn) p) hA)
  have hpre (j : ℕ) (a : Fin b) :
      Measurable (preRead L x (k := t) j a) ∧ PolyBounded (preRead L x (k := t) j a) := by
    by_cases hj : j = 0
    · unfold preRead
      simp only [if_pos hj, Training.hinit]
      have hm : Measurable (fun u : Fin (seeds L d + t) → ℝ => ∑ i : Fin d, eg u i * x a i) :=
        Finset.measurable_sum Finset.univ fun i _ => (measurable_eg _ i).mul measurable_const
      have hp : PolyBounded (fun u : Fin (seeds L d + t) → ℝ => ∑ i : Fin d, eg u i * x a i) :=
        PolyBounded.sum Finset.univ fun i _ => (polyBounded_eg i).mul (PolyBounded.const (x a i))
      exact ⟨(measurable_eg _ _).add (hm.mul measurable_const),
        (polyBounded_eg _).add (hp.mul (PolyBounded.const _))⟩
    · unfold preRead
      simp only [if_neg hj]
      exact ⟨(measurable_eg _ _).add (measurable_eg _ _), (polyBounded_eg _).add (polyBounded_eg _)⟩
  have hup (j : ℕ) (a : Fin b) :
      Measurable (upstreamRead (d := d) L (k := t) j a) ∧ PolyBounded (upstreamRead (d := d) L (k := t) j a) := by
    by_cases hj : j = L
    · unfold upstreamRead
      simp only [if_pos hj]
      exact ⟨measurable_eg _ _, polyBounded_eg _⟩
    · unfold upstreamRead
      simp only [if_neg hj]
      exact ⟨measurable_eg _ _, polyBounded_eg _⟩
  have hact (j : ℕ) (a : Fin b) :
      Measurable (activationRead L x φ (k := t) j a) ∧ PolyBounded (activationRead L x φ (k := t) j a) :=
    ⟨hmφ.comp (hpre j a).1, polyBounded_scalar_comp hbφ (hpre j a).2⟩
  have hadj (j : ℕ) (a : Fin b) :
      Measurable (adjointRead L x Dφ (k := t) j a) ∧ PolyBounded (adjointRead L x Dφ (k := t) j a) :=
    ⟨(h.borel.comp (hpre j a).1).mul (hup j a).1,
      (polyBounded_scalar_comp h.growth (hpre j a).2).mul (hup j a).2⟩
  have hzero : Measurable (fun _ : Fin (seeds L d + t) → ℝ => (0 : ℝ)) ∧
      PolyBounded (fun _ : Fin (seeds L d + t) → ℝ => (0 : ℝ)) :=
    ⟨measurable_const, PolyBounded.const 0⟩
  refine ⟨?_, fun j _ a => ⟨hact j a, hadj j a⟩⟩
  by_cases ha : t % b < b
  · by_cases ht : t < L * b
    · have e : gate L x φ Dφ t = activationRead L x φ (layerIndex L b t) ⟨t % b, ha⟩ :=
        funext fun u => by simp only [gate, dif_pos ha, if_pos ht]
      rw [e]
      exact hact _ _
    · by_cases hr : t < 2 * (L * b)
      · have e : gate L x φ Dφ t = adjointRead L x Dφ (layerIndex L b t + 1) ⟨t % b, ha⟩ :=
          funext fun u => by simp only [gate, dif_pos ha, if_neg ht, if_pos hr]
        rw [e]
        exact hadj _ _
      · have e : gate L x φ Dφ t = fun _ => 0 :=
          funext fun u => by simp only [gate, dif_pos ha, if_neg ht, if_neg hr]
        rw [e]
        exact hzero
  · have e : gate L x φ Dφ t = fun _ => 0 := funext fun u => by simp only [gate, dif_neg ha]
    rw [e]
    exact hzero

def trace : RowProgram L (seeds L d) where
  mat t := ⟨layerIndex L b t % (L + 1), Nat.mod_lt _ (Nat.succ_pos _)⟩
  tr t := decide (L * b ≤ t ∧ t < 2 * (L * b))
  σ := fun _ => 1
  φ := gate L x φ Dφ
  borel := fun t => (gate_regular L x h t).1.1
  μ := 0
  S := 1
  psd := Matrix.PosSemidef.one

local notation "P" => trace L x h
local notation "k₀" => 2 * (L * b)

theorem unpack_law (n : ℕ) : MeasurePreserving (unpack (d := d) L (n := n))
    (IV.ivLaw L n (0 : Fin (seeds L d) → ℝ) 1) (stdG (Param L d n)) := by
  let slot : Param L d n → (Fin n × Fin (seeds L d)) ⊕ Idx L n := fun
    | .inl (i, j) => .inl (i, ⟨j, by
        have := j.isLt
        unfold seeds
        omega⟩)
    | .inr (.inl m) => .inr m
    | .inr (.inr (.inl (s, i))) => .inl (i, ⟨d + s, by
        have := s.isLt
        unfold seeds
        omega⟩)
    | .inr (.inr (.inr i)) => .inl (i, Fin.last (d + L + 1))
  let recover : (Fin n × Fin (seeds L d)) ⊕ Idx L n → Param L d n := fun
    | .inl (i, j) =>
      if hj : (j : ℕ) < d then .inl (i, ⟨j, hj⟩)
      else if hs : (j : ℕ) < d + L + 1 then
        .inr (.inr (.inl (⟨j - d, by omega⟩, i)))
      else .inr (.inr (.inr i))
    | .inr m => .inr (.inl m)
  have hrecover : Function.LeftInverse recover slot := by
    intro p
    rcases p with ⟨i, j⟩ | (m | (⟨s, i⟩ | i))
    · simp [slot, recover, j.isLt]
    · rfl
    · have hlow : ¬ d + (s : ℕ) < d := by omega
      have hhigh : d + (s : ℕ) < d + L + 1 := by
        have := s.isLt
        omega
      have hsub : d + (s : ℕ) - d = (s : ℕ) := by omega
      simp [slot, recover, hlow, hhigh, hsub, s.is_le]
    · have hlow : ¬ d + L + 1 < d := by omega
      simp [slot, recover, hlow]
  have hcomp : unpack (d := d) L (n := n) ∘ IV.splitE =
      fun (w : (Fin n × Fin (seeds L d)) ⊕ Idx L n → ℝ) p => w (slot p) := by
    funext w p
    rcases p with ⟨i, j⟩ | (m | (⟨s, i⟩ | i)) <;> rfl
  have hm : Measurable (unpack (d := d) L (n := n)) := by
    refine measurable_pi_iff.2 fun p => ?_
    rcases p with ⟨i, j⟩ | (m | (⟨s, i⟩ | i))
    · exact (measurable_pi_apply _).comp ((measurable_pi_apply i).comp measurable_fst)
    · exact (measurable_pi_apply m).comp measurable_snd
    · exact (measurable_pi_apply _).comp ((measurable_pi_apply i).comp measurable_fst)
    · exact (measurable_pi_apply _).comp ((measurable_pi_apply i).comp measurable_fst)
  have hrow : IV.ivRow (0 : Fin (seeds L d) → ℝ) 1 = stdPi (seeds L d) := by
    rw [IV.ivRow_eq, CFC.sqrt_one]
    simp only [Matrix.one_mulVec, zero_add]
    change (stdPi (seeds L d)).map id = _
    rw [Measure.map_id]
  refine ⟨hm, ?_⟩
  rw [IV.ivLaw, hrow, ← IV.map_splitE, Measure.map_map hm IV.measurable_splitE, hcomp]
  exact stdG_map_comp hrecover.injective

theorem trace_backprop :
    (P).BackpropLike (fun i => decide (i.val = d + L + 1)) k₀ := by
  let ro : Fin (seeds L d) → Bool := fun i => decide (i.val = d + L + 1)
  let tr : ℕ → Bool := fun t => decide (L * b ≤ t ∧ t < k₀)
  refine ⟨?_, ?_, ?_⟩
  · intro i _
    rfl
  · intro i j hij
    change (1 : Matrix (Fin (seeds L d)) (Fin (seeds L d)) ℝ) i j = 0
    exact Matrix.one_apply_ne (fun he => hij (congrArg ro he))
  change IV.BPLikeV tr (gate L x φ Dφ) ro k₀
  intro t ht u
  let flipped := flipB (IV.oddV ro tr) u
  change gate L x φ Dφ t flipped = if tr t then -gate L x φ Dφ t u else gate L x φ Dφ t u
  have hread (c : ℕ) : eg flipped c = if IV.oddV ro tr c then -eg u c else eg u c := by
    by_cases hc : c < seeds L d + t
    · simp only [flipped, eg, dif_pos hc, flipB]
    · simp only [flipped, eg, dif_neg hc, neg_zero, ite_self]
  have hseed (c : ℕ) (hc : c < d + L + 1) : eg flipped c = eg u c := by
    have hs : c < seeds L d := by unfold seeds; omega
    rw [hread]
    simp [IV.oddV, hs, ro, Nat.ne_of_lt hc]
  have hforwardRead {c : ℕ} (hc : c < L * b) :
      eg flipped (seeds L d + c) = eg u (seeds L d + c) := by
    have hs : ¬ seeds L d + c < seeds L d := by omega
    have hsub : seeds L d + c - seeds L d = c := by omega
    rw [hread]
    simp [IV.oddV, hs, hsub, tr, not_le_of_gt hc]
  have hreverseRead {c : ℕ} (hc : seeds L d + L * b ≤ c) : eg flipped c = -eg u c := by
    by_cases hbound : c < seeds L d + t
    · have hs : ¬ c < seeds L d := by omega
      have hlo : L * b ≤ c - seeds L d := by omega
      have hhi : c - seeds L d < k₀ := by omega
      rw [hread]
      simp [IV.oddV, hs, tr, hlo, hhi]
    · simp only [eg, dif_neg hbound, neg_zero]
  have hpre (j : ℕ) (hj : j ≤ L) (a : Fin b) : preRead L x j a flipped = preRead L x j a u := by
    unfold preRead
    rw [hseed (d + j) (by omega)]
    by_cases hj₀ : j = 0
    · simp only [if_pos hj₀]
      apply congrArg (fun v : Fin d → ℝ => eg u (d + j) + Training.hinit (x a) v)
      funext i
      exact hseed i (by have := i.isLt; omega)
    · simp only [if_neg hj₀]
      have hj' : j - 1 + 1 = j := by omega
      have hprev : (j - 1) * b + (a : ℕ) < L * b := calc
        _ < (j - 1) * b + b := Nat.add_lt_add_left a.isLt _
        _ = (j - 1 + 1) * b := by rw [Nat.add_mul, Nat.one_mul]
        _ = j * b := by rw [hj']
        _ ≤ L * b := Nat.mul_le_mul_right b hj
      apply congrArg (fun v : ℝ => eg u (d + j) + v)
      simpa only [Nat.add_assoc] using hforwardRead hprev
  have hup (j : ℕ) (a : Fin b) : upstreamRead L j a flipped = -upstreamRead L j a u := by
    unfold upstreamRead
    by_cases hj : j = L
    · simp only [if_pos hj]
      have hs : d + L + 1 < seeds L d := by unfold seeds; omega
      rw [hread]
      simp [IV.oddV, hs, ro]
    · simp only [if_neg hj]
      exact hreverseRead (by omega)
  have hb : 0 < b := by
    by_cases hz : b = 0
    · simp [hz] at ht
    · omega
  have ha : t % b < b := Nat.mod_lt t hb
  by_cases hf : t < L * b
  · have htr : ¬ tr t = true := by simp [tr, not_le_of_gt hf]
    have hj : layerIndex L b t ≤ L := by
      rw [layerIndex, if_pos hf]
      exact (Nat.div_lt_of_lt_mul (m := t) (n := b) (k := L)
        (by simpa only [Nat.mul_comm] using hf)).le
    simp only [if_neg htr, gate, dif_pos ha, if_pos hf, activationRead, hpre _ hj]
  · have htr : tr t = true := by simp [tr, Nat.le_of_not_gt hf, ht]
    have hL : 0 < L := by
      by_cases hz : L = 0
      · simp [hz] at ht
      · omega
    have hj : layerIndex L b t + 1 ≤ L := by
      rw [layerIndex, if_neg hf]
      have := Nat.sub_le (L - 1) ((t - L * b) / b)
      omega
    simp only [if_pos htr, gate, dif_pos ha, if_neg hf, if_pos ht, adjointRead, hpre _ hj, hup, mul_neg]

/-- Quotient and remainder decode a slot in a layer. -/
private theorem layer_slot (s : ℕ) (a : Fin b) :
    (s * b + a) / b = s ∧ (s * b + a) % b = a := by
  have hb : 0 < b := Nat.zero_lt_of_lt a.isLt
  constructor
  · rw [Nat.add_comm (s * b), Nat.add_mul_div_right _ _ hb, Nat.div_eq_of_lt a.isLt, zero_add]
  · rw [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt a.isLt]

/-- A forward slot uses its layer's physical matrix. -/
private theorem forward_slot (s : ℕ) (hs : s < L) (a : Fin b) :
    let t := s * b + a.val
    t < L * b ∧ (P).mat t = Fin.castSucc ⟨s, hs⟩ ∧ (P).tr t = false ∧
      (P).φ t = activationRead L x φ s a := by
  have hsb := Nat.mul_le_mul_right b (show s + 1 ≤ L by omega)
  rw [Nat.succ_mul] at hsb
  have ht : s * b + a.val < L * b := by
    have := a.isLt
    omega
  obtain ⟨hdiv, hmod⟩ := layer_slot s a
  have hidx : layerIndex L b (s * b + a.val) = s := by
    rw [layerIndex, if_pos ht, hdiv]
  refine ⟨ht, ?_, ?_, ?_⟩
  · apply Fin.ext
    simpa only [trace, hidx, Fin.val_castSucc] using Nat.mod_eq_of_lt (show s < L + 1 by omega)
  · simp [trace, show ¬ L * b ≤ s * b + a.val by omega]
  · funext u
    simp only [trace, gate, hmod, a.isLt, dif_pos, hidx, ht, if_pos, Fin.eta]

/-- A reverse slot uses the transpose of the corresponding forward matrix. -/
private theorem reverse_slot (r : ℕ) (hr : r < L) (a : Fin b) :
    let t := L * b + r * b + a.val
    L * b ≤ t ∧ t < k₀ ∧ (P).mat t = Fin.castSucc ⟨L - (r + 1), by omega⟩ ∧
      (P).tr t = true ∧ (P).φ t = adjointRead L x Dφ (L - r) a := by
  intro t
  have htd : t = L * b + r * b + a.val := rfl
  clear_value t
  have ht : L * b ≤ t := by
    omega
  have hrb := Nat.mul_le_mul_right b (show r + 1 ≤ L by omega)
  rw [Nat.succ_mul] at hrb
  have ht' : t < k₀ := by
    have := a.isLt
    omega
  have hsub : t - L * b = r * b + a.val := by
    omega
  have hdiv := (layer_slot r a).1
  have hidx : layerIndex L b t = L - (r + 1) := by
    rw [layerIndex, if_neg (not_lt.mpr ht), hsub, hdiv]
    omega
  have he : t % b = a.val := by
    rw [show t = (L + r) * b + a.val by rw [htd, Nat.add_mul]]
    exact (layer_slot (L + r) a).2
  refine ⟨ht, ht', ?_, ?_, ?_⟩
  · apply Fin.ext
    simpa only [trace, hidx, Fin.val_castSucc] using
      Nat.mod_eq_of_lt (show L - (r + 1) < L + 1 by omega)
  · simp [trace, ht, ht']
  · funext u
    simp only [trace, gate, he, a.isLt, dif_pos, hidx, not_lt.mpr ht, ht', ↓reduceIte,
      show L - (r + 1) + 1 = L - r by omega, Fin.eta]

/-- Seed reads are unchanged by matrix instructions. -/
private theorem row_seed {n k : ℕ} (q : Draw L (seeds L d) n) (i : Fin n)
    (c : Fin (seeds L d)) : eg ((P).row k q i) c = q.1 i c := by
  change eg ((P).row k q i) (Fin.castAdd k c : Fin (seeds L d + k)) = _
  rw [eg_of_lt]
  exact Fin.append_left _ _ c

/-- Appending an instruction preserves earlier coordinates. -/
private theorem row_prefix {n : ℕ} (q : Draw L (seeds L d) n) (i : Fin n)
    {k K : ℕ} (hk : k ≤ K) {c : ℕ} (hc : c < seeds L d + k) :
    eg ((P).row K q i) c = eg ((P).row k q i) c := by
  induction K, hk using Nat.le_induction with
  | base => rfl
  | succ K hK ih =>
    by_cases hs : c < seeds L d
    · exact (row_seed L x h q i ⟨c, hs⟩).trans (row_seed L x h q i ⟨c, hs⟩).symm
    · let j : Fin K := ⟨c - seeds L d, by omega⟩
      have e : seeds L d + j.val = c := by
        dsimp [j]
        omega
      rw [← ih, ← e]
      change eg ((P).row (K + 1) q i) (Fin.natAdd (seeds L d) j.castSucc : Fin _) =
        eg ((P).row K q i) (Fin.natAdd (seeds L d) j : Fin _)
      simp only [eg_of_lt, Fin.append_right, IV.gvarsV, Fin.snoc_castSucc]

/-- Physical matrices retain the unit trace scale. -/
private theorem physical_slot_scale {t s : ℕ} (hs : s < L)
    (hm : (P).mat t = Fin.castSucc ⟨s, hs⟩) : (P).scale t = 1 := by
  have hne : (P).mat t ≠ Fin.last L := by
    intro e
    have hv := congrArg Fin.val (hm.symm.trans e)
    change s = L at hv
    omega
  rw [RowProgram.scale, if_neg hne]
  rfl

/-- The new coordinate is the executed matrix action on the gate inputs. -/
private theorem row_instruction {n K t : ℕ} (q : Draw L (seeds L d) n) (i : Fin n)
    (ht : t < K) {s : ℕ} (hs : s < L) (hm : (P).mat t = Fin.castSucc ⟨s, hs⟩) :
    eg ((P).row K q i) (seeds L d + t) =
      (if (P).tr t then Ops.linearT (1 / Real.sqrt n) (weight (unpack L q) s)
          (fun j => (P).φ t ((P).row t q j))
        else Ops.linear (1 / Real.sqrt n) (weight (unpack L q) s)
          (fun j => (P).φ t ((P).row t q j))) i := by
  rw [row_prefix L x h q i (c := seeds L d + t) (show t + 1 ≤ K by omega) (by omega)]
  change eg ((P).row (t + 1) q i) (Fin.natAdd (seeds L d) (Fin.last t) : Fin _) = _
  have hw : blk (NoRank.Initial.zeroExtend q.2) ((P).mat t) = weight (unpack L q) s := by
    rw [hm]
    funext j l
    simp only [blk, NoRank.Initial.zeroExtend, Fin.snoc_castSucc, hs, dif_pos, weight, unpack]
  have hin : IV.inpV (P).scale (IV.liftV (P).φ) IV.zeroV q.1
      (IV.gvarsV (P).mat (P).tr (P).scale (IV.liftV (P).φ) IV.zeroV n q.1 t
        (NoRank.Initial.zeroExtend q.2)) = fun j => (P).φ t ((P).row t q j) := by
    funext j
    exact (congrArg (· * (P).φ t ((P).row t q j)) (physical_slot_scale L x h hs hm)).trans
      (one_mul _)
  simp only [eg_of_lt, Fin.append_right, IV.gvarsV, Fin.snoc_last, hw, hin]

theorem trace_execution {n : ℕ} (q : Draw L (seeds L d) n) (s : ℕ) (hs : s ≤ L)
    (a : Fin b) (i : Fin n) :
    let u := (P).row k₀ q i
    preRead L x s a u = pre φ (unpack L q) (x a) s i ∧
    adjointRead L x Dφ s a u = delta φ Dφ (unpack L q) (x a) (L - s) i := by
  have hbias (j : ℕ) (hj : j ≤ L) (k : ℕ) (i : Fin n) :
      eg ((P).row k q i) (d + j) = bias (unpack L q) j i := by
    have hj' : j < L + 1 := by omega
    rw [bias, dif_pos hj']
    exact row_seed L x h q i ⟨d + j, by
      unfold seeds
      omega⟩
  have hf (j : ℕ) : j ≤ L → ∀ k, j * b ≤ k → ∀ i : Fin n,
      preRead L x j a ((P).row k q i) = pre φ (unpack L q) (x a) j i := by
    induction j with
    | zero =>
      intro _ k _ i
      have hu (l : Fin d) : eg ((P).row k q i) l = unpack L q (.inl (i,l)) :=
        row_seed L x h q i ⟨l, by
          have := l.isLt
          unfold seeds
          omega⟩
      simp only [preRead, hbias 0 (Nat.zero_le L), pre, Pi.add_apply, Training.hinit,
        Training.hid, Ops.linear_apply, hu, ↓reduceIte]
      ring
    | succ j ih =>
      intro hj k hk i
      have hlt : j < L := by omega
      obtain ⟨_, hm, htr, hg⟩ := forward_slot L x h j hlt a
      have ht : j * b + a.val < k := by
        rw [Nat.succ_mul] at hk
        have := a.isLt
        omega
      have hin (l : Fin n) : activationRead L x φ j a ((P).row (j * b + a.val) q l) =
          φ (pre φ (unpack L q) (x a) j l) :=
        congrArg φ (ih hlt.le (j * b + a.val) (by omega) l)
      simp only [preRead, hbias (j + 1) hj, Nat.succ_ne_zero, if_false, Nat.add_sub_cancel,
        pre, Pi.add_apply]
      rw [Nat.add_assoc (seeds L d) (j * b) a.val, row_instruction L x h q i ht hlt hm, htr, if_neg Bool.false_ne_true, hg]
      simp only [hin, add_comm]
  have hr (r : ℕ) : r ≤ L → ∀ k, L * b + r * b ≤ k → ∀ i : Fin n,
      adjointRead L x Dφ (L - r) a ((P).row k q i) = delta φ Dφ (unpack L q) (x a) r i := by
    induction r with
    | zero =>
      intro _ k hk i
      have hp := hf L le_rfl k (by omega) i
      have hv : eg ((P).row k q i) (d + L + 1) = reader (unpack L q) i :=
        row_seed L x h q i (Fin.last (d + L + 1))
      simp only [Nat.sub_zero, adjointRead, hp, upstreamRead, ↓reduceIte, hv, delta, mul_comm]
    | succ r ih =>
      intro hrL k hk i
      have hp := hf (L - (r + 1)) (by omega) k
        (le_trans (Nat.mul_le_mul_right b (show L - (r + 1) ≤ L by omega)) (by omega)) i
      have hlt : r < L := by omega
      obtain ⟨_, _, hm, htr, hg⟩ := reverse_slot L x h r hlt a
      have ht : L * b + r * b + a.val < k := by
        rw [Nat.succ_mul] at hk
        have := a.isLt
        omega
      have hin (l : Fin n) : adjointRead L x Dφ (L - r) a ((P).row (L * b + r * b + a.val) q l) =
          delta φ Dφ (unpack L q) (x a) r l := ih hlt.le (L * b + r * b + a.val) (by omega) l
      simp only [adjointRead, hp, upstreamRead, show L - (r + 1) ≠ L by omega, ↓reduceIte,
        show L - 1 - (L - (r + 1)) = r by omega, delta]
      rw [show seeds L d + L * b + r * b + a.val = seeds L d + (L * b + r * b + a.val) by omega,
        row_instruction L x h q i ht (by omega) hm, htr, if_pos rfl, hg]
      simp only [hin]
  exact ⟨hf s hs k₀ (le_trans (Nat.mul_le_mul_right b hs) (by omega)) i,
    by simpa only [show L - (L - s) = s by omega] using
      hr (L - s) (by omega) k₀ (by
        have := Nat.mul_le_mul_right b (show L - s ≤ L by omega)
        omega) i⟩

local notation "N" => seeds L d + k₀
local notation "χ" => cls (RowProgram.encMat (trace L x h)) (RowProgram.encTr (trace L x h))
local notation "chol" =>
  limStage χ (RowProgram.encScale (trace L x h)) (RowProgram.encGate (trace L x h))
local notation "inputAt" =>
  inp (RowProgram.encScale (trace L x h)) (RowProgram.encGate (trace L x h))
local notation "Z" => RowProgram.gaussianRow (trace L x h) k₀

/-- Identity seed covariance makes decoding the encoded row transparent. -/
private theorem decode_identity {k : ℕ} (u : Fin (seeds L d + k) → ℝ) :
    IV.encRow 0 (1 : Matrix (Fin (seeds L d)) (Fin (seeds L d)) ℝ) u k = u := by
  funext c
  by_cases hc : c.val < seeds L d
  · simp only [IV.encRow, dif_pos hc, Pi.zero_apply, zero_add, Matrix.one_apply, ite_mul,
      one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, if_true, Fin.val_mk, eg_of_lt]
  · rw [IV.encRow, dif_neg hc, eg_of_lt]

/-- The encoded Cholesky coordinates already include the standard seeds. -/
private theorem gaussianRow_eq : Z = mv (chol N) := by
  funext z
  change IV.encRow 0 (CFC.sqrt (1 : Matrix (Fin (seeds L d)) (Fin (seeds L d)) ℝ))
    (mv (chol N) z) k₀ = _
  rw [CFC.sqrt_one, decode_identity]

/-- Coordinate second moments in a Gaussian prefix are its encoded input Gram. -/
private theorem cholesky_pairs (K : ℕ) : K ≤ N → ∀ c e : Fin K,
    (∫ z, mv (chol K) z c * mv (chol K) z e ∂stdPi K) =
      if χ c = χ e then
        ∫ z, inputAt K c (mv (chol K) z) * inputAt K e (mv (chol K) z) ∂stdPi K
      else 0 := by
  have hg (t : ℕ) (ht : t < k₀) : Programs.Measurable.Controlled ((P).φ t) :=
    RowProgram.polynomial_controlled (gate_regular L x h t).1.2
  obtain ⟨hm, h₂⟩ := (P).encoded_moments hg
  have hinput (K t : ℕ) : Measurable (inputAt K t) := by
    by_cases ht : t ≤ K
    · have e : inputAt K t =
          fun u => (P).encScale t * (P).encGate t fun i => u (Fin.castLE ht i) :=
        funext fun u => dif_pos ht
      rw [e]
      exact ((hm t).comp (measurable_pi_iff.2 fun i => measurable_pi_apply (Fin.castLE ht i))).const_mul _
    · have e : inputAt K t = fun _ => 0 := funext fun u => dif_neg ht
      rw [e]
      exact measurable_const
  induction K with
  | zero =>
    intro _ c _
    exact c.elim0
  | succ K ih =>
    intro hK c e
    have hgram {r t : ℕ} (hr : r ≤ K) (ht : t ≤ K) :
        (∫ z, inputAt (K + 1) r (mv (chol (K + 1)) z) *
          inputAt (K + 1) t (mv (chol (K + 1)) z) ∂stdPi (K + 1)) =
        ∫ z, inputAt K r (mv (chol K) z) * inputAt K t (mv (chol K) z) ∂stdPi K := by
      have hi : ∀ z, Fin.init (mv (chol (K + 1)) z) = mv (chol K) (Fin.init z) :=
        fun z => funext (mv_limStage_castSucc χ (P).encScale (P).encGate K z)
      simp only [inp_init _ _ hr, inp_init _ _ ht, hi]
      have hf := (((hinput K r).mul (hinput K t)).comp (continuous_mv (chol K)).measurable)
      have hmap := integral_map (μ := stdPi (K + 1)) (measurable_init K).aemeasurable
        hf.aestronglyMeasurable
      rw [stdPi_map_init] at hmap
      exact hmap.symm
    have hlast (t : Fin (K + 1)) :
        (∫ z, mv (chol (K + 1)) z (Fin.last K) * mv (chol (K + 1)) z t ∂stdPi (K + 1)) =
        if χ K = χ t then
          ∫ z, inputAt (K + 1) K (mv (chol (K + 1)) z) *
            inputAt (K + 1) t (mv (chol (K + 1)) z) ∂stdPi (K + 1)
        else 0 := by
      have ht : t.val ≤ K := Nat.le_of_lt_succ t.isLt
      have he := (gaussian_innovation_step (P).encMat (P).encTr (P).encScale (P).encGate hm K
        (h₂ K (by omega))).1 t
      simp only [choleskyLaw, Programs.Measurable.popGram] at he
      have hp := (measurable_pi_apply (Fin.last K) : Measurable (fun u : Fin (K + 1) → ℝ => u (Fin.last K))).mul
        (measurable_pi_apply t)
      have hmap := integral_map (μ := stdPi (K + 1)) (continuous_mv (chol (K + 1))).measurable.aemeasurable
        hp.aestronglyMeasurable
      have hmap2 := integral_map (μ := stdPi K) (continuous_mv (chol K)).measurable.aemeasurable
        ((hinput K K).mul (hinput K t)).aestronglyMeasurable
      refine hmap.symm.trans (he.trans ?_)
      rw [hgram le_rfl ht]
      exact congrArg (fun v => if χ K = χ t then v else 0) hmap2
    refine Fin.lastCases (hlast e) (fun c => ?_) c
    refine Fin.lastCases ?_ (fun e => ?_) e
    · simpa only [Fin.val_last, mul_comm, eq_comm] using hlast c.castSucc
    · simp only [mv_limStage_castSucc, Fin.val_castSucc]
      have hf := ((measurable_pi_apply c).mul (measurable_pi_apply e)).comp (continuous_mv (chol K)).measurable
      have hmap := integral_map (μ := stdPi (K + 1)) (measurable_init K).aemeasurable
        hf.aestronglyMeasurable
      rw [stdPi_map_init] at hmap
      rw [hgram c.isLt.le e.isLt.le]
      exact hmap.symm.trans (ih (by omega) c e)

/-- Each seed is an independent centred Gaussian coordinate of variance one. -/
private theorem seed_pair (c e : Fin (seeds L d)) :
    (∫ z, eg (Z z) c * eg (Z z) e ∂stdPi N) = if c = e then 1 else 0 := by
  have hc : c.val < seeds L d := c.isLt
  have he : e.val < seeds L d := e.isLt
  have hclass : χ c = χ e ↔ c = e := by
    simp only [cls_eq_iff, IV.encMat_lt _ hc, IV.encMat_lt _ he, IV.encTr_lt _ hc, IV.encTr_lt _ he,
      eq_self_iff_true, and_true]
    constructor
    · intro hce
      have hv := congrArg Fin.val hce
      simp only [Fin.val_natAdd] at hv
      exact Fin.ext (by omega)
    · intro hce
      subst e
      rfl
  have hi (j : Fin (seeds L d)) (u : Fin N → ℝ) : inputAt N j u = 1 := by
    have hj : j.val < seeds L d := j.isLt
    simp only [inp, dif_pos (show j.val ≤ N by omega), IV.encSig, hj, ↓reduceIte,
      IV.encPhiP, not_le.mpr hj, mul_one]
  rw [gaussianRow_eq]
  change (∫ z, eg (mv (chol N) z) (Fin.castAdd k₀ c : Fin N) *
    eg (mv (chol N) z) (Fin.castAdd k₀ e : Fin N) ∂stdPi N) = _
  simp only [eg_of_lt]
  rw [cholesky_pairs L x h N le_rfl]
  simp only [Fin.val_castAdd, hclass, hi, mul_one, integral_const, probReal_univ, one_smul]

/-- A physical matrix output has zero covariance with every seed. -/
private theorem seed_slot_pair (c : Fin (seeds L d)) {t : ℕ} (ht : t < k₀) :
    (∫ z, eg (Z z) c * eg (Z z) (seeds L d + t) ∂stdPi N) = 0 := by
  have hne : χ c ≠ χ (seeds L d + t) := by
    intro he
    have hm := ((cls_eq_iff _ _).mp he).1
    simp only [RowProgram.encMat] at hm
    rw [IV.encMat_lt _ c.isLt, IV.encMat_ge _ (Nat.le_add_right _ _), Nat.add_sub_cancel_left] at hm
    have hv := congrArg Fin.val hm
    simp only [Fin.val_natAdd, Fin.val_castAdd] at hv
    have hb := ((P).mat t).isLt
    omega
  rw [gaussianRow_eq]
  change (∫ z, eg (mv (chol N) z) (Fin.castAdd k₀ c : Fin N) *
    eg (mv (chol N) z) (Fin.natAdd (seeds L d) ⟨t, ht⟩ : Fin N) ∂stdPi N) = _
  simp only [eg_of_lt]
  rw [cholesky_pairs L x h N le_rfl]
  simp only [Fin.val_castAdd, Fin.val_natAdd, Fin.val_mk, hne, ↓reduceIte]

/-- Different orientations are orthogonal in the Gaussian row. -/
private theorem opposite_slot_pair {t u : ℕ} (ht : t < k₀) (hu : u < k₀) (htr : (P).tr t ≠ (P).tr u) :
    (∫ z, eg (Z z) (seeds L d + t) * eg (Z z) (seeds L d + u) ∂stdPi N) = 0 := by
  have hne : χ (seeds L d + t) ≠ χ (seeds L d + u) := by
    intro he
    have hh := ((cls_eq_iff _ _).mp he).2
    simp only [RowProgram.encTr] at hh
    rw [IV.encTr_ge _ (Nat.le_add_right _ _), IV.encTr_ge _ (Nat.le_add_right _ _),
      Nat.add_sub_cancel_left, Nat.add_sub_cancel_left] at hh
    exact htr hh
  rw [gaussianRow_eq]
  change (∫ z, eg (mv (chol N) z) (Fin.natAdd (seeds L d) ⟨t, ht⟩ : Fin N) *
    eg (mv (chol N) z) (Fin.natAdd (seeds L d) ⟨u, hu⟩ : Fin N) ∂stdPi N) = _
  simp only [eg_of_lt]
  rw [cholesky_pairs L x h N le_rfl]
  simp only [Fin.val_castAdd, Fin.val_natAdd, Fin.val_mk, hne, ↓reduceIte]

/-- A physical slot reads the same gate in the encoded trace. -/
private theorem encoded_slot_input {t s : ℕ} (ht : t < k₀) (hs : s < L)
    (hm : (P).mat t = Fin.castSucc ⟨s, hs⟩) (u : Fin N → ℝ) :
    inputAt N (seeds L d + t) u = (P).φ t (fun c => eg u c) := by
  have hle : seeds L d + t ≤ N := by omega
  rw [inp, dif_pos hle]
  change IV.encSig (P).scale (seeds L d) (seeds L d + t) *
    IV.encPhiP 0 (CFC.sqrt (1 : Matrix (Fin (seeds L d)) (Fin (seeds L d)) ℝ))
      (P).φ (seeds L d + t) (fun c => u (Fin.castLE hle c)) = _
  rw [IV.encSig_add, physical_slot_scale L x h hs hm, one_mul, CFC.sqrt_one, IV.encPhiP_add,
    decode_identity]
  apply congrArg ((P).φ t)
  funext c
  exact (eg_of_lt u (Fin.castLE hle c)).symm

/-- Two uses of the same oriented matrix have the second moment of their inputs. -/
private theorem same_slot_pair {t u : ℕ} (ht : t < k₀) (hu : u < k₀)
    (hm : (P).mat t = (P).mat u) (htr : (P).tr t = (P).tr u) :
    (∫ z, eg (Z z) (seeds L d + t) * eg (Z z) (seeds L d + u) ∂stdPi N) =
      ∫ z, inputAt N (seeds L d + t) (Z z) * inputAt N (seeds L d + u) (Z z) ∂stdPi N := by
  have hc : χ (seeds L d + t) = χ (seeds L d + u) := by
    refine (cls_eq_iff _ _).2 ⟨?_, ?_⟩
    · simp only [RowProgram.encMat]
      rw [IV.encMat_ge _ (Nat.le_add_right _ _), IV.encMat_ge _ (Nat.le_add_right _ _),
        Nat.add_sub_cancel_left, Nat.add_sub_cancel_left, hm]
    · simp only [RowProgram.encTr]
      rw [IV.encTr_ge _ (Nat.le_add_right _ _), IV.encTr_ge _ (Nat.le_add_right _ _),
        Nat.add_sub_cancel_left, Nat.add_sub_cancel_left, htr]
  rw [gaussianRow_eq]
  change (∫ z, eg (mv (chol N) z) (Fin.natAdd (seeds L d) ⟨t, ht⟩ : Fin N) *
    eg (mv (chol N) z) (Fin.natAdd (seeds L d) ⟨u, hu⟩ : Fin N) ∂stdPi N) = _
  simp only [eg_of_lt]
  rw [cholesky_pairs L x h N le_rfl]
  simp only [Fin.val_natAdd, Fin.val_mk, hc, ↓reduceIte]

/-- A read within the prefix is unchanged by restricting the row. -/
private theorem eg_prefix {p q c : ℕ} (u : Fin q → ℝ) (hc : c < p) :
    eg (fun j : Fin p => eg u j) c = eg u c := by
  rw [eg, dif_pos hc]

/-- A noninitial layer owns the preceding forward block. -/
private theorem preceding_slot {s k : ℕ} (hs : s ≠ 0) (hk : s * b ≤ k) (a : Fin b) :
    (s - 1) * b + a.val < k := by
  cases s with
  | zero => exact (hs rfl).elim
  | succ s =>
    rw [Nat.succ_mul] at hk
    simpa only [Nat.add_sub_cancel] using (show s * b + a.val < k by
      have := a.isLt
      omega)

/-- The forward row read is already present at the start of its layer. -/
private theorem pre_prefix {s k K : ℕ} (hs : s ≤ L) (hk : s * b ≤ k) (a : Fin b)
    (u : Fin (seeds L d + K) → ℝ) :
    preRead L x s a (fun c : Fin (seeds L d + k) => eg u c) = preRead L x s a u := by
  have he (i : Fin d) : eg (fun c : Fin (seeds L d + k) => eg u c) i = eg u i :=
    eg_prefix u (by
      have := i.isLt
      unfold seeds
      omega)
  have hb : d + s < seeds L d + k := by
    unfold seeds
    omega
  simp only [preRead, eg_prefix u hb, he]
  split_ifs with h0
  · rfl
  · rw [eg_prefix u (show seeds L d + (s - 1) * b + a.val < seeds L d + k by
      have := preceding_slot h0 hk a
      omega)]

/-- The reverse gate only reads coordinates from its forward and reverse predecessors. -/
private theorem adjoint_prefix {s k K : ℕ} (hs : s ≤ L) (hk : L * b + (L - s) * b ≤ k)
    (a : Fin b) (u : Fin (seeds L d + K) → ℝ) :
    adjointRead L x Dφ s a (fun c : Fin (seeds L d + k) => eg u c) = adjointRead L x Dφ s a u := by
  have hf := (Nat.mul_le_mul_right b hs).trans (show L * b ≤ k by omega)
  simp only [adjointRead, pre_prefix L x hs hf, upstreamRead]
  split_ifs with he
  · rw [eg_prefix u (show d + L + 1 < seeds L d + k by
      unfold seeds
      omega)]
  · rw [eg_prefix u (show seeds L d + L * b + (L - 1 - s) * b + a.val < seeds L d + k by
      have hp := preceding_slot (show L - s ≠ 0 by omega) (show (L - s) * b ≤ k - L * b by omega) a
      rw [show L - s - 1 = L - 1 - s by omega] at hp
      omega)]

/-- Forward Gaussian outputs have the activation pairing of their source layer. -/
private theorem forward_slot_pair (s : ℕ) (hs : s < L) (i j : Fin b) :
    (∫ z, eg (Z z) (seeds L d + s * b + i.val) * eg (Z z) (seeds L d + s * b + j.val) ∂stdPi N) =
      (P).meanTest (k := k₀) (fun u => activationRead L x φ s i u * activationRead L x φ s j u) := by
  obtain ⟨hi, hmi, hti, hgi⟩ := forward_slot L x h s hs i
  obtain ⟨hj, hmj, htj, hgj⟩ := forward_slot L x h s hs j
  have hi' : s * b + i.val < k₀ := by omega
  have hj' : s * b + j.val < k₀ := by omega
  rw [Nat.add_assoc (seeds L d) (s * b) i.val, Nat.add_assoc (seeds L d) (s * b) j.val,
    same_slot_pair L x h hi' hj' (hmi.trans hmj.symm) (hti.trans htj.symm)]
  unfold RowProgram.meanTest
  refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
  beta_reduce
  rw [encoded_slot_input L x h hi' hs hmi, encoded_slot_input L x h hj' hs hmj, hgi, hgj]
  simp only [activationRead, pre_prefix L x hs.le (Nat.le_add_right (s * b) i.val),
    pre_prefix L x hs.le (Nat.le_add_right (s * b) j.val)]

/-- The transpose Gaussian outputs have the adjoint pairing of the layer above. -/
private theorem reverse_slot_pair (r : ℕ) (hr : r < L) (i j : Fin b) :
    (∫ z, eg (Z z) (seeds L d + (L * b + r * b + i.val)) *
      eg (Z z) (seeds L d + (L * b + r * b + j.val)) ∂stdPi N) =
      (P).meanTest (k := k₀) (fun u => adjointRead L x Dφ (L - r) i u * adjointRead L x Dφ (L - r) j u) := by
  obtain ⟨_, hi, hmi, hti, hgi⟩ := reverse_slot L x h r hr i
  obtain ⟨_, hj, hmj, htj, hgj⟩ := reverse_slot L x h r hr j
  have hs : L - (r + 1) < L := by omega
  rw [same_slot_pair L x h hi hj (hmi.trans hmj.symm) (hti.trans htj.symm)]
  unfold RowProgram.meanTest
  refine integral_congr_ae (Filter.Eventually.of_forall fun z => ?_)
  beta_reduce
  rw [encoded_slot_input L x h hi hs hmi, encoded_slot_input L x h hj hs hmj, hgi, hgj]
  have he : L - (L - r) = r := by omega
  rw [adjoint_prefix L x (k := L * b + r * b + i.val) (show L - r ≤ L by omega)
      (by
        rw [he]
        omega) i (Z z),
    adjoint_prefix L x (k := L * b + r * b + j.val) (show L - r ≤ L by omega)
      (by
        rw [he]
        omega) j (Z z)]

/-- Products of two coordinate reads of the Gaussian row are integrable. -/
private theorem register_mul_integrable (c e : ℕ) :
    Integrable (fun z => eg (Z z) c * eg (Z z) e) (stdPi N) := by
  rw [gaussianRow_eq]
  by_cases hc : c < N
  · by_cases he : e < N
    · simpa only [eg, dif_pos hc, dif_pos he] using IV.integrable_mv_mul (chol N) ⟨c, hc⟩ ⟨e, he⟩
    · simp only [eg, dif_neg he, mul_zero]
      exact integrable_zero _ _ _
  · simp only [eg, dif_neg hc, zero_mul]
    exact integrable_zero _ _ _

/-- The initial preactivation reads the fixed-dimensional embedding and its bias. -/
private theorem pre_zero_sum {k : ℕ} (a : Fin b) (u : Fin (seeds L d + k) → ℝ) :
    preRead L x 0 a u = ∑ l : Fin (d + 1),
      Fin.snoc (α := fun _ => ℝ) (fun i : Fin d => x a i / Real.sqrt d) 1 l * eg u l := by
  rw [Fin.sum_univ_castSucc]
  simp only [preRead, Nat.add_zero, if_pos rfl, Fin.snoc_castSucc, Fin.snoc_last, Fin.val_castSucc,
    Fin.val_last, one_mul, Training.hinit, Finset.sum_mul, div_eq_mul_inv, one_mul]
  rw [add_comm]
  congr 1
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Later preactivations add the bias to the preceding forward output. -/
private theorem pre_succ_sum {k : ℕ} (s : ℕ) (a : Fin b) (u : Fin (seeds L d + k) → ℝ) :
    preRead L x (s + 1) a u = ∑ l : Fin 2,
      eg u (![d + (s + 1), seeds L d + s * b + a.val] l) := by
  simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one, preRead, Nat.succ_ne_zero,
    if_false, Nat.add_sub_cancel]

/-- Linear coordinate combinations commute with the Cholesky map. -/
private theorem register_sum_mv {ι : Type*} [Fintype ι] (c : Fin b → ι → ℕ) (w : Fin b → ι → ℝ) :
    ∃ A : Matrix (Fin b) (Fin N) ℝ, ∀ z,
      (fun a => ∑ j, w a j * eg (Z z) (c a j)) = A *ᵥ z := by
  refine ⟨Matrix.of (fun a l => ∑ j, w a j * eg (fun i => chol N i l) (c a j)), ?_⟩
  rw [gaussianRow_eq]
  intro z
  funext a
  have he (p : ℕ) : eg (mv (chol N) z) p = ∑ l, eg (fun i => chol N i l) p * z l := by
    by_cases hp : p < N
    · simp only [eg, dif_pos hp, mv]
    · simp only [eg, dif_neg hp, zero_mul, Finset.sum_const_zero]
  simp only [Matrix.mulVec, dotProduct, Matrix.of_apply, he, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun j _ => by ring

/-- The preactivation vector is a linear image of the Gaussian innovations. -/
private theorem pre_read_matrix (s : ℕ) : ∃ A : Matrix (Fin b) (Fin N) ℝ, ∀ z,
    (fun a => preRead L x s a (Z z)) = A *ᵥ z := by
  cases s with
  | zero =>
    simpa only [pre_zero_sum] using register_sum_mv L x h
      (fun _ (l : Fin (d + 1)) => l.val)
      (fun a => Fin.snoc (α := fun _ => ℝ) (fun i => x a i / Real.sqrt d) 1)
  | succ s =>
    simpa only [pre_succ_sum, one_mul] using register_sum_mv L x h
      (fun a l => ![d + (s + 1), seeds L d + s * b + a.val] l) (fun _ _ => 1)

/-- The covariance of two linear Gaussian reads is the scalar product of their coefficients. -/
private theorem mulVec_pair_moment (A B : Matrix (Fin b) (Fin N) ℝ) (i j : Fin b) :
    (∫ z, (A *ᵥ z) i * (B *ᵥ z) j ∂stdPi N) = (A * B.transpose) i j := by
  have hint (k l : Fin N) : Integrable (fun z : Fin N → ℝ => z k * z l) (stdPi N) := by
    rw [← stdG_fin]
    exact (memLp_coord k).integrable_mul (memLp_coord l)
  simp only [Matrix.mulVec, dotProduct, Matrix.mul_apply, Matrix.transpose_apply]
  rw [IV.integral_sum_mul_sum (A i) (B j) (fun k (z : Fin N → ℝ) => z k) (fun l z => z l) hint]
  simp only [integral_coord_mul, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, if_true]

/-- The fixed-input Gram and shared bias determine the initial preactivation covariance. -/
private theorem pre_zero_pair (i j : Fin b) :
    (∫ z, preRead L x 0 i (Z z) * preRead L x 0 j (Z z) ∂stdPi N) = cov φ x 0 i j + 1 := by
  let c (l : Fin (d + 1)) : Fin (seeds L d) := ⟨l, by
    have := l.isLt
    unfold seeds
    omega⟩
  let w (a : Fin b) : Fin (d + 1) → ℝ :=
    Fin.snoc (α := fun _ => ℝ) (fun l : Fin d => x a l / Real.sqrt d) 1
  have hseed (l m : Fin (d + 1)) :
      (∫ z, eg (Z z) l * eg (Z z) m ∂stdPi N) = if l = m then 1 else 0 := by
    have hc : c l = c m ↔ l = m :=
      ⟨fun e => Fin.ext (congrArg (Fin.val (n := seeds L d)) e), congrArg c⟩
    simpa only [hc] using seed_pair L x h (c l) (c m)
  simp only [pre_zero_sum]
  rw [IV.integral_sum_mul_sum (w i) (w j) (fun l z => eg (Z z) l) (fun m z => eg (Z z) m)
    (fun l m => register_mul_integrable L x h l m)]
  simp only [hseed, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq, Finset.mem_univ, if_true]
  rw [Fin.sum_univ_castSucc]
  simp only [w, Fin.snoc_castSucc, Fin.snoc_last, one_mul, cov, CLT.gram, Matrix.of_apply]
  congr 1
  calc
    (∑ l : Fin d, x i l / Real.sqrt d * (x j l / Real.sqrt d)) =
        (∑ l : Fin d, x i l * x j l) / (Real.sqrt d * Real.sqrt d) := by
      rw [Finset.sum_div]
      exact Finset.sum_congr rfl fun l _ => div_mul_div_comm _ _ _ _
    _ = _ := by rw [← pow_two, Real.sq_sqrt (Nat.cast_nonneg d)]

/-- The covariance of a later layer adds the shared bias variance to the forward Gram. -/
private theorem pre_succ_pair (s : ℕ) (hs : s < L) (i j : Fin b) :
    (∫ z, preRead L x (s + 1) i (Z z) * preRead L x (s + 1) j (Z z) ∂stdPi N) =
      (P).meanTest (k := k₀) (fun u => activationRead L x φ s i u * activationRead L x φ s j u) + 1 := by
  let c : Fin (seeds L d) := ⟨d + (s + 1), by
    unfold seeds
    omega⟩
  let p (a : Fin b) := seeds L d + s * b + a.val
  let R (q : ℕ) (z : Fin N → ℝ) := eg (Z z) q
  have hic (c e : ℕ) : Integrable (fun z => R c z * R e z) (stdPi N) :=
    register_mul_integrable L x h c e
  have hbb : (∫ z, R c z * R c z ∂stdPi N) = 1 := (seed_pair L x h c c).trans (if_pos rfl)
  have hbf (a : Fin b) : (∫ z, R c z * R (p a) z ∂stdPi N) = 0 := by
    have ht : s * b + a.val < L * b := (forward_slot L x h s hs a).1
    simpa only [p, R, Nat.add_assoc] using seed_slot_pair L x h c (t := s * b + a.val) (by omega)
  have hfb : (∫ z, R (p i) z * R c z ∂stdPi N) = 0 := by
    simpa only [mul_comm] using hbf i
  simp only [preRead, Nat.succ_ne_zero, if_false, Nat.add_sub_cancel]
  change (∫ z, (R c z + R (p i) z) * (R c z + R (p j) z) ∂stdPi N) = _
  simp only [add_mul]
  simp only [mul_add]
  have hff : (∫ z, R (p i) z * R (p j) z ∂stdPi N) =
      (P).meanTest (k := k₀) (fun u => activationRead L x φ s i u * activationRead L x φ s j u) :=
    forward_slot_pair L x h s hs i j
  have h1 : Integrable (fun z => R c z * R c z + R c z * R (p j) z) (stdPi N) :=
    (hic c c).add (hic c (p j))
  have h2 : Integrable (fun z => R (p i) z * R c z + R (p i) z * R (p j) z) (stdPi N) :=
    (hic (p i) c).add (hic (p i) (p j))
  rw [integral_add h1 h2, integral_add (hic c c) (hic c (p j)),
    integral_add (hic (p i) c) (hic (p i) (p j)), hbb, hbf, hfb, hff]
  ring

/-- A measurable test of the preactivations depends only on their Gaussian covariance. -/
private theorem pre_gaussian_mean (s : ℕ) (hs : s ≤ L)
    (hprev : ∀ p, s = p + 1 → ∀ i j : Fin b,
      (P).meanTest (k := k₀) (fun u => activationRead L x φ p i u * activationRead L x φ p j u) =
        cov φ x (p + 1) i j)
    {f : (Fin b → ℝ) → ℝ} (hf : Measurable f) :
    (P).meanTest (k := k₀) (fun u => f (fun a => preRead L x s a u)) =
      CLT.gaussMean f (fun i j => cov φ x s i j + 1) := by
  obtain ⟨A, hA⟩ := pre_read_matrix L x h s
  have hcov : A * A.transpose = (fun i j => cov φ x s i j + 1) := by
    ext i j
    rw [← mulVec_pair_moment L A A i j]
    have hentry (z : Fin N → ℝ) (a : Fin b) : (A *ᵥ z) a = preRead L x s a (Z z) :=
      congrFun (hA z).symm a
    simp only [hentry]
    cases s with
    | zero => exact pre_zero_pair L x h i j
    | succ s => rw [pre_succ_pair L x h s (by omega) i j, hprev s rfl i j]
  simp only [RowProgram.meanTest, hA]
  simpa only [stdG_fin, hcov, CLT.gaussMean] using Blocks.integral_mulVec_stdG A f hf

/-- The forward preactivations use the preceding activation Gram and the shared bias [M:220-227]. -/
theorem forward_pair_mean (s : ℕ) (hs : s ≤ L) (i j : Fin b) :
    (P).meanTest (k := k₀) (fun u => activationRead L x φ s i u * activationRead L x φ s j u) =
      cov φ x (s + 1) i j := by
  obtain ⟨_, _, hφ⟩ := h.regular
  have hm : Measurable φ := hφ.continuous.measurable.comp (measurable_pi_iff.2 fun _ => measurable_id)
  have step (s : ℕ) : s ≤ L → ∀ i j : Fin b,
      (P).meanTest (k := k₀) (fun u => activationRead L x φ s i u * activationRead L x φ s j u) =
        cov φ x (s + 1) i j := by
    induction s with
    | zero =>
      intro hs i j
      exact pre_gaussian_mean L x h 0 hs (fun p hp => (by omega : False).elim)
        ((hm.comp (measurable_pi_apply i)).mul (hm.comp (measurable_pi_apply j)))
    | succ s ih =>
      intro hs i j
      refine pre_gaussian_mean L x h (s + 1) hs (fun p hp => ?_)
        ((hm.comp (measurable_pi_apply i)).mul (hm.comp (measurable_pi_apply j)))
      have he : p = s := by omega
      subst p
      exact ih (by omega)
  exact step s hs i j

/-- A layer's incoming adjoints are linear reads of the Gaussian row. -/
private theorem upstream_read_matrix (s : ℕ) : ∃ B : Matrix (Fin b) (Fin N) ℝ, ∀ z,
    (fun a => upstreamRead L s a (Z z)) = B *ᵥ z := by
  let c (a : Fin b) := if s = L then d + L + 1 else seeds L d + L * b + (L - 1 - s) * b + a.val
  have he (a : Fin b) (z : Fin N → ℝ) : eg (Z z) (c a) = upstreamRead L s a (Z z) := by
    simp only [c, upstreamRead]
    split_ifs
    all_goals rfl
  simpa only [Fin.sum_univ_one, one_mul, he] using
    register_sum_mv L x h (fun a (_ : Fin 1) => c a) (fun _ _ => 1)

/-- The forward preactivations and the incoming adjoints use orthogonal Gaussian classes. -/
private theorem pre_upstream_independent (s : ℕ) (hs : s ≤ L) :
    IndepFun (fun z (a : Fin b) => preRead L x s a (Z z)) (fun z (a : Fin b) => upstreamRead L s a (Z z)) (stdPi N) := by
  let c (a : Fin b) := if s = L then d + L + 1 else seeds L d + L * b + (L - 1 - s) * b + a.val
  let v : Fin (seeds L d) := Fin.last (d + L + 1)
  have hread (j : Fin b) (z : Fin N → ℝ) : upstreamRead L s j (Z z) = eg (Z z) (c j) := by
    simp only [upstreamRead, c]
    split_ifs
    all_goals rfl
  have hseed (k : Fin (seeds L d)) (hk : k.val < d + L + 1) (j : Fin b) :
      (∫ z, eg (Z z) k * eg (Z z) (c j) ∂stdPi N) = 0 := by
    by_cases he : s = L
    · have hn : k ≠ v := by
        intro hkv
        have hv := congrArg Fin.val hkv
        change k.val = d + L + 1 at hv
        omega
      have hcj : c j = d + L + 1 := if_pos he
      rw [hcj]
      exact (seed_pair L x h k v).trans (if_neg hn)
    · have ht := (reverse_slot L x h (L - 1 - s) (by omega) j).2.1
      have hcj : c j = seeds L d + (L * b + (L - 1 - s) * b + j.val) := by
        simp only [c, if_neg he]
        omega
      rw [hcj]
      exact seed_slot_pair L x h k ht
  have hslot {t : ℕ} (ht : t < k₀) (hf : (P).tr t = false) (j : Fin b) :
      (∫ z, eg (Z z) (seeds L d + t) * eg (Z z) (c j) ∂stdPi N) = 0 := by
    by_cases he : s = L
    · have hcj : c j = d + L + 1 := if_pos he
      rw [hcj]
      exact Eq.trans (integral_congr_ae (Filter.Eventually.of_forall fun z => mul_comm _ _))
        (seed_slot_pair L x h v ht)
    · obtain ⟨_, hu, _, hr, _⟩ := reverse_slot L x h (L - 1 - s) (by omega) j
      have hn : (P).tr t ≠ (P).tr (L * b + (L - 1 - s) * b + j.val) := by
        rw [hf, hr]
        exact Bool.false_ne_true
      have hcj : c j = seeds L d + (L * b + (L - 1 - s) * b + j.val) := by
        simp only [c, if_neg he]
        omega
      rw [hcj]
      exact opposite_slot_pair L x h ht hu hn
  have hcross (i j : Fin b) :
      (∫ z, preRead L x s i (Z z) * upstreamRead L s j (Z z) ∂stdPi N) = 0 := by
    simp only [hread]
    cases s with
    | zero =>
      simp only [pre_zero_sum]
      rw [IV.integral_sum_mul (Fin.snoc (α := fun _ => ℝ) (fun l : Fin d => x i l / Real.sqrt d) 1)
        (fun l z => eg (Z z) l) (fun z => eg (Z z) (c j))
        (fun l => register_mul_integrable L x h l (c j))]
      refine Finset.sum_eq_zero fun l _ => ?_
      have hl := l.isLt
      let k : Fin (seeds L d) := ⟨l.val, by
        unfold seeds
        omega⟩
      have hk : k.val < d + L + 1 := by
        change l.val < d + L + 1
        omega
      rw [hseed k hk j, mul_zero]
    | succ s =>
      let k : Fin (seeds L d) := ⟨d + (s + 1), by
        unfold seeds
        omega⟩
      obtain ⟨ht, _, ht', _⟩ := forward_slot L x h s (by omega) i
      have htk : s * b + i.val < k₀ := by
        change s * b + i.val < L * b at ht
        omega
      have hk : k.val < d + L + 1 := by
        change d + (s + 1) < d + L + 1
        omega
      simp only [preRead, Nat.succ_ne_zero, if_false, Nat.add_sub_cancel, add_mul]
      have e1 : Integrable (fun z => eg (Z z) (d + (s + 1)) * eg (Z z) (c j)) (stdPi N) :=
        register_mul_integrable L x h _ _
      have e2 : Integrable (fun z => eg (Z z) (seeds L d + s * b + i.val) * eg (Z z) (c j))
          (stdPi N) :=
        register_mul_integrable L x h _ _
      have h1 : (∫ z, eg (Z z) (d + (s + 1)) * eg (Z z) (c j) ∂stdPi N) = 0 := hseed k hk j
      have h2 : (∫ z, eg (Z z) (seeds L d + s * b + i.val) * eg (Z z) (c j) ∂stdPi N) = 0 := by
        rw [Nat.add_assoc (seeds L d) (s * b) i.val]
        exact hslot htk ht' j
      rw [integral_add e1 e2, h1, h2, add_zero]
  obtain ⟨A, hA⟩ := pre_read_matrix L x h s
  obtain ⟨B, hB⟩ := upstream_read_matrix L x h s
  have hA' : (fun z a => preRead L x s a (Z z)) = (A.mulVecLin : (Fin N → ℝ) → Fin b → ℝ) := funext hA
  have hB' : (fun z a => upstreamRead L s a (Z z)) = (B.mulVecLin : (Fin N → ℝ) → Fin b → ℝ) := funext hB
  rw [hA', hB', ← stdG_fin]
  apply indepFun_linear
  intro i j
  have hi (z : Fin N → ℝ) : (A *ᵥ z) i = preRead L x s i (Z z) := congrFun (hA z).symm i
  have hj (z : Fin N → ℝ) : (B *ᵥ z) j = upstreamRead L s j (Z z) := congrFun (hB z).symm j
  have hm := mulVec_pair_moment L A B i j
  simp only [hi, hj, hcross, Matrix.mul_apply, Matrix.transpose_apply] at hm
  simpa only [coefOf, Matrix.mulVecLin_apply, Matrix.mulVec_single_one, Matrix.col, Matrix.transpose_apply] using hm.symm

/-- Independence factors the derivative pairing from the incoming adjoint pairing. -/
private theorem adjoint_pair_factor (s : ℕ) (hs : s ≤ L) (i j : Fin b) :
    (P).meanTest (k := k₀) (fun u => adjointRead L x Dφ s i u * adjointRead L x Dφ s j u) =
      CLT.gaussMean (fun v => Dφ (v i) * Dφ (v j)) (fun a a' => cov φ x s a a' + 1) *
        ∫ z, upstreamRead L s i (Z z) * upstreamRead L s j (Z z) ∂stdPi N := by
  let f (v : Fin b → ℝ) := Dφ (v i) * Dφ (v j)
  let g (v : Fin b → ℝ) := v i * v j
  have hf : Measurable f := (h.borel.comp (measurable_pi_apply i)).mul (h.borel.comp (measurable_pi_apply j))
  have hg : Measurable g := (measurable_pi_apply i).mul (measurable_pi_apply j)
  obtain ⟨A, hA⟩ := pre_read_matrix L x h s
  obtain ⟨B, hB⟩ := upstream_read_matrix L x h s
  have hmA : Measurable (fun z a => preRead L x s a (Z z)) := by
    rw [funext hA]
    exact Blocks.measurable_mulVec A
  have hmB : Measurable (fun z (a : Fin b) => upstreamRead L s a (Z z)) := by
    rw [funext hB]
    exact Blocks.measurable_mulVec B
  have he := ((pre_upstream_independent L x h s hs).comp hf hg).integral_fun_mul_eq_mul_integral
    (hf.comp hmA).aestronglyMeasurable (hg.comp hmB).aestronglyMeasurable
  have hpre := pre_gaussian_mean L x h s hs (fun p hp => forward_pair_mean L x h p (by omega)) hf
  rw [RowProgram.meanTest] at hpre ⊢
  have hfun : (fun z => adjointRead L x Dφ s i (Z z) * adjointRead L x Dφ s j (Z z)) =
      fun z => f (fun a => preRead L x s a (Z z)) * g (fun a => upstreamRead L s a (Z z)) := by
    funext z
    simp only [f, g, adjointRead]
    ring
  rw [hfun]
  refine he.trans ?_
  exact congrArg₂ (· * ·) hpre rfl

/-- Independent forward and reverse Gaussian classes factor each derivative pairing [M:247-258,F:179-189]. -/
theorem backward_pair_mean (s : ℕ) (hs : s ≤ L) (i j : Fin b) :
    (P).meanTest (k := k₀) (fun u =>
      adjointRead L x Dφ s i u * adjointRead L x Dφ s j u) = backwardCov φ Dφ x L (L - s) i j := by
  have step (r : ℕ) : r ≤ L →
      (P).meanTest (k := k₀) (fun u =>
        adjointRead L x Dφ (L - r) i u * adjointRead L x Dφ (L - r) j u) =
      backwardCov φ Dφ x L r i j := by
    induction r with
    | zero =>
      intro _
      let v : Fin (seeds L d) := Fin.last (d + L + 1)
      have hread : (∫ z, upstreamRead L L i (Z z) * upstreamRead L L j (Z z) ∂stdPi N) = 1 := by
        have hu (a : Fin b) (z : Fin N → ℝ) : upstreamRead L L a (Z z) = eg (Z z) (v : ℕ) :=
          if_pos rfl
        simp only [hu]
        exact (seed_pair L x h v v).trans (if_pos rfl)
      rw [Nat.sub_zero, adjoint_pair_factor L x h L le_rfl i j, hread, mul_one]
      simp only [backwardCov, Fin.prod_univ_succ, Fin.prod_univ_zero, mul_one, Fin.val_zero, Nat.sub_zero]
    | succ r ih =>
      intro hr
      have hread : (∫ z, upstreamRead L (L - (r + 1)) i (Z z) * upstreamRead L (L - (r + 1)) j (Z z)
          ∂stdPi N) =
          (P).meanTest (k := k₀) (fun u => adjointRead L x Dφ (L - r) i u * adjointRead L x Dφ (L - r) j u) := by
        simpa only [upstreamRead, if_neg (show L - (r + 1) ≠ L by omega),
          show L - 1 - (L - (r + 1)) = r by omega, Nat.add_assoc] using
          reverse_slot_pair L x h r (by omega) i j
      have hprod := Fin.prod_univ_castSucc (fun q : Fin (r + 1 + 1) =>
        CLT.gaussMean (fun v => Dφ (v i) * Dφ (v j)) (fun a a' => cov φ x (L - q.val) a a' + 1))
      change backwardCov φ Dφ x L (r + 1) i j = backwardCov φ Dφ x L r i j *
        CLT.gaussMean (fun v => Dφ (v i) * Dφ (v j)) (fun a a' => cov φ x (L - (r + 1)) a a' + 1) at hprod
      rw [adjoint_pair_factor L x h (L - (r + 1)) (by omega) i j, hread, ih (by omega), hprod, mul_comm]
  simpa only [show L - (L - s) = s by omega] using step (L - s) (by omega)

/-- At zero input, only the matching hidden bias changes the corresponding feature. -/
private lemma quadratic_bias_gradient {n : ℕ} (w : Param 0 1 n → ℝ) (i : Fin n) :
    gradient (output (fun z => z ^ 2)) w (0 : Fin 1 → ℝ) (.inr (.inr (.inl (0, i)))) =
      (2 * w (.inr (.inr (.inl (0, i)))) * reader w i) / Real.sqrt n := by
  let R (j : Fin n) : (Param 0 1 n → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj (.inr (.inr (.inr j)))
  let B (j : Fin n) : (Param 0 1 n → ℝ) →L[ℝ] ℝ := ContinuousLinearMap.proj (.inr (.inr (.inl (0, j))))
  have hout : (fun u : Param 0 1 n → ℝ => output (fun z => z ^ 2) u (0 : Fin 1 → ℝ)) =
      fun u => (Real.sqrt n)⁻¹ * ∑ j, R j u * (B j u) ^ 2 := by
    funext u
    simp [output, pre, Training.hid_apply, bias, reader, CLT.readout, R, B, div_eq_mul_inv, mul_comm]
  have hR (j : Fin n) : HasFDerivAt (R j) (R j) w := (R j).hasFDerivAt
  have hB (j : Fin n) : HasFDerivAt (B j) (B j) w := (B j).hasFDerivAt
  have hsum := HasFDerivAt.fun_sum (u := Finset.univ) (fun j _ => (hR j).fun_mul ((hB j).pow 2))
  have hD := hsum.const_mul ((Real.sqrt n)⁻¹)
  rw [gradient, hout, hD.fderiv]
  have hread (j : Fin n) :
      (Pi.single (.inr (.inr (.inl (0, i))) : Param 0 1 n) (1 : ℝ) : Param 0 1 n → ℝ) (.inr (.inr (.inr j))) = 0 := by
    simp [Pi.single_apply]
  simp only [smul_apply, sum_apply,
    ContinuousLinearMap.add_apply, smul_eq_mul, R, B, ContinuousLinearMap.proj_apply, hread, mul_zero, add_zero]
  rw [Finset.sum_eq_single i]
  · simp [Pi.single_apply, reader, div_eq_mul_inv, two_nsmul] <;> ring
  · intro j _ hji
    simp [Pi.single_apply, hji, Ne.symm hji]
  · simp

/-- The bias and readout slots give iid row pairs for the fourth-moment bound. -/
private lemma quadratic_bias_rate :
    Rate.CvI Rate.InvSqRate (fun n => stdG (Param 0 1 n))
      (fun n w => ∑ i : Fin n, gradient (output (fun z => z ^ 2)) w (0 : Fin 1 → ℝ)
        (.inr (.inr (.inl (0, i)))) ^ 2) 4 := by
  let slot (n : ℕ) (p : Fin n × Fin 2) : Param 0 1 n :=
    if p.2 = 0 then .inr (.inr (.inr p.1)) else .inr (.inr (.inl (0, p.1)))
  have hinj (n : ℕ) : Function.Injective (slot n) := by
    rintro ⟨i, j⟩ ⟨i', j'⟩ h
    fin_cases j <;> fin_cases j' <;> simpa [slot] using h
  let rows (n : ℕ) (w : Param 0 1 n → ℝ) (i : Fin n) (j : Fin 2) := w (slot n (i, j))
  have hm (n : ℕ) : Measurable (rows n) :=
    measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply (slot n (i, j))
  have hlaw (n : ℕ) : (stdG (Param 0 1 n)).map (rows n) = Limits.weightLaw n 2 := by
    let select (w : Param 0 1 n → ℝ) (p : Fin n × Fin 2) := w (slot n p)
    let nest (z : Fin n × Fin 2 → ℝ) (i : Fin n) (j : Fin 2) := z (i, j)
    have hs : Measurable select := measurable_pi_iff.2 fun p => measurable_pi_apply (slot n p)
    have ht : Measurable nest := measurable_pi_iff.2 fun i => measurable_pi_iff.2 fun j => measurable_pi_apply (i, j)
    change (stdG (Param 0 1 n)).map (nest ∘ select) = _
    rw [← Measure.map_map ht hs, show (stdG (Param 0 1 n)).map select = _ from stdG_map_comp (hinj n)]
    exact Blocks.stdG_nested n 2
  let F (u : Fin 2 → ℝ) := 4 * (u 0 ^ 2 * u 1 ^ 2)
  have hF : Measurable F := by
    dsimp [F]
    fun_prop
  have hind : iIndepFun (fun j (u : Fin 2 → ℝ) => u j) (stdPi 2) :=
    iIndepFun_pi (X := fun _ (z : ℝ) => z) (fun _ => aemeasurable_id)
  have hp (k : ℕ) : IndepFun (fun u : Fin 2 → ℝ => u 0 ^ k) (fun u => u 1 ^ k) (stdPi 2) :=
    (hind.indepFun (by decide : (0 : Fin 2) ≠ 1)).comp (measurable_id.pow_const k) (measurable_id.pow_const k)
  have h8 (j : Fin 2) : Integrable (fun u : Fin 2 → ℝ => u j ^ 8) (stdPi 2) := by
    have hj := (memLp_id_gaussianReal (μ := 0) (v := 1) 8).comp_measurePreserving
      (measurePreserving_eval (fun _ : Fin 2 => gaussianReal 0 1) j)
    simpa only [stdPi, Function.comp_apply, id_eq, Function.eval, Real.norm_eq_abs,
      Even.pow_abs (by decide : Even 8)] using hj.integrable_norm_pow (by norm_num : (8 : ℕ) ≠ 0)
  have hF4 : MemLp F 4 (stdPi 2) := by
    refine (memLp_norm_rpow_iff (q := 4) hF.aestronglyMeasurable (by simp) (by simp)).1 ?_
    rw [ENNReal.div_self (by simp) (by simp), memLp_one_iff_integrable]
    refine (((hp 8).integrable_mul (h8 0) (h8 1)).const_mul (4 ^ 4)).congr
      (Filter.Eventually.of_forall fun u => ?_)
    simp only [ENNReal.toReal_ofNat, Real.norm_eq_abs]
    have hu : 0 ≤ F u := by
      dsimp [F]
      positivity
    rw [show (4 : ℝ) = ((4 : ℕ) : ℝ) by norm_num, Real.rpow_natCast, abs_of_nonneg hu]
    dsimp [F]
    ring
  have hmean : (∫ u, F u ∂(stdPi 2)) = 4 := by
    have hsq (j : Fin 2) : (∫ u : Fin 2 → ℝ, u j ^ 2 ∂(stdPi 2)) = 1 := by
      rw [integral_stdPi_coord j (by fun_prop : Measurable fun z : ℝ => z ^ 2)]
      exact Limits.gaussAvg_sq 1
    have hmom := (hp 2).integral_mul_eq_mul_integral
      ((measurable_pi_apply (0 : Fin 2)).pow_const 2).aestronglyMeasurable
      ((measurable_pi_apply (1 : Fin 2)).pow_const 2).aestronglyMeasurable
    dsimp only [F]
    rw [integral_const_mul, show (∫ u : Fin 2 → ℝ, u 0 ^ 2 * u 1 ^ 2 ∂(stdPi 2)) = _ from hmom]
    simp only [hsq, mul_one]
  have hLLN : Rate.CvI Rate.InvSqRate (fun n => Limits.weightLaw n 2)
      (fun n (u : Fin n → Fin 2 → ℝ) => (∑ i, F (u i)) / n) 4 := by
    intro ε hε
    obtain ⟨C, -, hC⟩ := Rate.lln_pi_fourth_le (stdPi 2) hF4 hε
    simp only [hmean] at hC
    exact Rate.rateIdeal_invSqRate.ofReal_inv_sq (fun _ => prob_le_one) fun n hn => hC n hn
  refine Rate.CvI.congr ?_ (Rate.CvI.transport Rate.rateIdeal_invSqRate hm hlaw hLLN)
  intro n w
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [quadratic_bias_gradient, div_pow, Real.sq_sqrt (Nat.cast_nonneg n)]
  simp only [F, rows, slot, ↓reduceIte, if_neg (by decide : (1 : Fin 2) ≠ 0), reader]
  congr 1 <;> ring

/- TP2 eq:MLPGradKernelRec [M:254-257], verbatim from maintext.tex:
(\zeta,\bar{\zeta})&\sim\Gaus\left(0,\left(\begin{array}{cc}
    C^{l}(\xi,\xi) & C^{l}(\xi,\bar{\xi})\\
    C^{l}(\bar{\xi},\xi) & C^{l}(\bar{\xi},\bar{\xi})
    \end{array}\right)+1\right)
   The derivative arguments at [M:242] are h^l and h̄^l.
   One hidden layer, one scalar input ξ = 0, unit Gaussian weights and bias, φ(z) = z² and Dφ(z) = 2z
   satisfy [M:165-172,651-660]. The independent readout enters only the backward signal, linearly.
   Then h¹ has variance 1, C¹ = 3 and D² = 1. -/
/-- TP2 [M:249-257] evaluates the derivative on the preactivation, with covariance C^{l-1}+1. -/
theorem quadratic_gate_covariance_index :
    let x : Fin 1 → Fin 1 → ℝ := 0
    let C₁ := cov (fun z => z ^ 2) x 1
    Rate.CvI Rate.InvSqRate (fun n => stdG (Param 0 1 n))
      (fun n w => ∑ i : Fin n, gradient (output (fun z => z ^ 2)) w (x 0) (.inr (.inr (.inl (0,i)))) ^ 2) 4 ∧
      backwardCov (fun z => z ^ 2) (fun z => 2 * z) x 0 0 0 0 = 4 ∧
      CLT.gaussMean (fun u : Fin 1 → ℝ => (2 * u 0) ^ 2) (fun a a' => C₁ a a' + 1) = 16 := by
  dsimp only
  refine ⟨quadratic_bias_rate, ?_⟩
  have hzero : cov (fun z => z ^ 2) (0 : Fin 1 → Fin 1 → ℝ) 0 = 0 := by
    funext i j
    simp [cov, CLT.gram]
  have hmean (f : ℝ → ℝ) (hf : Measurable f) (v : NNReal) :
      CLT.gaussMean (fun u : Fin 1 → ℝ => f (u 0)) (fun _ _ => (v : ℝ)) = Limits.gaussAvg f v := by
    let S : Matrix (Fin 1) (Fin 1) ℝ := fun _ _ => (v : ℝ)
    have hV : S.PosSemidef := CLT.posSemidef_fin_one.2 (show (0 : ℝ) ≤ v by positivity)
    unfold CLT.gaussMean Limits.gaussAvg
    simpa only [S, Real.toNNReal_coe] using CLT.integral_eval_multivariateGaussian hV hf
  have hderiv (v : NNReal) :
      CLT.gaussMean (fun u : Fin 1 → ℝ => (2 * u 0) ^ 2) (fun _ _ => (v : ℝ)) = 4 * (v : ℝ) := by
    rw [hmean (fun z => (2 * z) ^ 2) (by fun_prop) v, Limits.gaussAvg]
    simp_rw [show ∀ z : ℝ, (2 * z) ^ 2 = 4 * z ^ 2 from fun z => by ring]
    rw [integral_const_mul]
    exact congrArg (fun t : ℝ => 4 * t) (Limits.gaussAvg_sq v)
  have hone : cov (fun z => z ^ 2) (0 : Fin 1 → Fin 1 → ℝ) 1 = fun _ _ => 3 := by
    funext i j
    rw [Subsingleton.elim i (0 : Fin 1), Subsingleton.elim j (0 : Fin 1)]
    change CLT.gaussMean (fun u : Fin 1 → ℝ => u 0 ^ 2 * u 0 ^ 2)
      (fun a a' => cov (fun z => z ^ 2) (0 : Fin 1 → Fin 1 → ℝ) 0 a a' + 1) = 3
    simp only [hzero, Matrix.zero_apply, zero_add]
    simp_rw [show ∀ z : ℝ, z ^ 2 * z ^ 2 = z ^ 4 from fun z => by ring]
    calc
      _ = Limits.gaussAvg (fun z => z ^ 4) 1 := by
        simpa using hmean (fun z => z ^ 4) (by fun_prop) 1
      _ = 3 := by norm_num [Limits.gaussAvg, Limits.integral_pow_four_gaussianReal]
  constructor
  · simp only [backwardCov, Fin.prod_univ_one, Nat.zero_sub, hzero, Matrix.zero_apply, zero_add, ← sq]
    simpa using hderiv 1
  · rw [hone]
    have hv := hderiv 4
    norm_num at hv ⊢ <;> exact hv

end TensorEngine.TPCor.NTK.MLP
