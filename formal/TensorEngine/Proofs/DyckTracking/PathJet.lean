/- A mixed derivative lists its directions with repetitions. Each zero parameter factor
   in a product needs its own occurrence of the corresponding direction. -/
import Mathlib.Analysis.Calculus.LineDeriv.Basic
import Mathlib.Analysis.Calculus.ContDiff.Operations
import TensorEngine.Proofs.DyckTracking.Paths

open Finset
open scoped ContDiff

noncomputable section

namespace TensorEngine.DyckTracking.PathJet

open BorelFeedback.VarDim Programs

abbrev Knobs (L : ℕ) := ℝ × (Fin L → ℝ)

variable {L K M : ℕ} {C : Type} {E : Type} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Scalar source translation, followed by variations of the link parameters. -/
def source : Knobs L := (1, 0)
def axis (i : Fin L) : Knobs L := (0, Pi.single i 1)

def D (v : E) (f : E → ℝ) (x : E) : ℝ := lineDeriv ℝ f x v

def mixed : List E → (E → ℝ) → E → ℝ
  | [], f => f
  | v :: vs, f => mixed vs (D v f)

lemma D_eq {f : E → ℝ} (hf : ContDiff ℝ ∞ f) (v x : E) :
    D v f x = fderiv ℝ f x v :=
  (hf.differentiable (by simp) x).lineDeriv_eq_fderiv

lemma smooth_D {f : E → ℝ} (hf : ContDiff ℝ ∞ f) (v : E) : ContDiff ℝ ∞ (D v f) := by
  rw [show D v f = fun x => fderiv ℝ f x v from funext (D_eq hf v)]
  exact (hf.fderiv_right le_rfl).clm_apply contDiff_const

lemma smooth_mixed {f : E → ℝ} (hf : ContDiff ℝ ∞ f) (vs : List E) : ContDiff ℝ ∞ (mixed vs f) := by
  induction vs generalizing f with
  | nil => exact hf
  | cons v vs ih => exact ih (smooth_D hf v)

lemma D_add {f g : E → ℝ} (hf : ContDiff ℝ ∞ f) (hg : ContDiff ℝ ∞ g) (v : E) :
    D v (fun x => f x + g x) = fun x => D v f x + D v g x := by
  funext x
  rw [D_eq (hf.add hg), D_eq hf, D_eq hg,
    fderiv_fun_add (hf.differentiable (by simp) x) (hg.differentiable (by simp) x)]
  rfl

lemma D_mul {f g : E → ℝ} (hf : ContDiff ℝ ∞ f) (hg : ContDiff ℝ ∞ g) (v : E) :
    D v (fun x => f x * g x) = fun x => f x * D v g x + D v f x * g x := by
  funext x
  rw [D_eq (hf.mul hg), D_eq hf, D_eq hg,
    fderiv_fun_mul (hf.differentiable (by simp) x) (hg.differentiable (by simp) x)]
  simp [mul_comm]

lemma D_sum {ι : Type} {s : Finset ι} {f : ι → E → ℝ} (hf : ∀ i ∈ s, ContDiff ℝ ∞ (f i)) (v : E) :
    D v (fun x => ∑ i ∈ s, f i x) = fun x => ∑ i ∈ s, D v (f i) x := by
  funext x
  rw [D_eq (ContDiff.sum hf), fderiv_fun_sum (fun i hi => (hf i hi).differentiable (by simp) x),
    _root_.sum_apply]
  exact sum_congr rfl fun i hi => (D_eq (hf i hi) v x).symm

lemma mixed_add {f g : E → ℝ} (hf : ContDiff ℝ ∞ f) (hg : ContDiff ℝ ∞ g) (vs : List E) (p : E) :
    mixed vs (fun x => f x + g x) p = mixed vs f p + mixed vs g p := by
  induction vs generalizing f g with
  | nil => rfl
  | cons v vs ih =>
    rw [mixed, D_add hf hg]
    exact ih (smooth_D hf _) (smooth_D hg _)

lemma mixed_sum {ι : Type} {s : Finset ι} {f : ι → E → ℝ}
    (hf : ∀ i ∈ s, ContDiff ℝ ∞ (f i)) (vs : List E) (p : E) :
    mixed vs (fun x => ∑ i ∈ s, f i x) p = ∑ i ∈ s, mixed vs (f i) p := by
  induction vs generalizing f with
  | nil => rfl
  | cons v vs ih =>
    rw [mixed, D_sum hf]
    exact ih (fun i hi => smooth_D (hf i hi) _)

lemma mixed_zero (vs : List E) : mixed vs (fun _ => 0) = fun _ => 0 := by
  induction vs with
  | nil => rfl
  | cons v vs ih =>
    rw [mixed, show D v (fun _ => (0 : ℝ)) = fun _ => 0 by
      ext
      simp [D, lineDeriv]]
    exact ih

variable {α : List (Fin L)} {p : Knobs L}

private lemma choose_factor {f g : Knobs L → ℝ} (hf : ContDiff ℝ ∞ f) (hg : ContDiff ℝ ∞ g)
    (hne : mixed (α.map axis) (fun x => f x * g x) p ≠ 0) :
    ∃ β γ : List (Fin L), (∀ i, β.count i + γ.count i = α.count i) ∧
      mixed (β.map axis) f p ≠ 0 ∧ mixed (γ.map axis) g p ≠ 0 := by
  induction α generalizing f g with
  | nil =>
    exact ⟨[], [], fun _ => rfl, (mul_ne_zero_iff.mp hne).1, (mul_ne_zero_iff.mp hne).2⟩
  | cons a α ih =>
    rw [List.map_cons, mixed, D_mul hf hg, mixed_add (hf.mul (smooth_D hg _)) ((smooth_D hf _).mul hg)] at hne
    by_cases h : mixed (α.map axis) (fun x => f x * D (axis a) g x) p = 0
    · rw [h, zero_add] at hne
      obtain ⟨β, γ, hc, hb, hg'⟩ := ih (smooth_D hf _) hg hne
      exact ⟨a::β, γ, fun i => by
        simp only [List.count_cons, ← hc]
        omega, hb, hg'⟩
    · obtain ⟨β, γ, hc, hb, hg'⟩ := ih hf (smooth_D hg _) h
      exact ⟨β, a::γ, fun i => by
        simp only [List.count_cons, ← hc]
        omega, hb, hg'⟩

private lemma axis_needed {l : Fin L} (hz : p.2 l = 0)
    (hne : mixed (α.map axis) (fun x => x.2 l) p ≠ 0) : 0 < α.count l := by
  cases α with
  | nil => exact absurd hz hne
  | cons a α =>
    by_cases ha : l = a
    · simp [ha]
    have he : D (axis a) (fun x => x.2 l) = fun _ => 0 := by
      funext x
      simp [D, lineDeriv, axis, ha]
    rw [List.map_cons, mixed, he, mixed_zero] at hne
    exact (hne rfl).elim

/-- A table label can occur at many different links. -/
abbrev Table (L : ℕ) := Fin L → ℕ → ℕ → ℝ

/-- A chronological influence path, listed backwards from the last read.
The middle gate is an earlier opposite use, not a reconstruction of one. -/
inductive Path (U : Usage C M 0) (B : Table L) (d : Fin K → ℝ) : ℕ → List (Fin L) → Prop
  | start {k : ℕ} {j : Fin K} : j.val ∈ U.reads k → d j ≠ 0 → Path U B d k []
  | link {k r : ℕ} {j : Fin K} {l : Fin L} {ls : List (Fin L)} :
      j.val ∈ U.reads k → r ∈ U.partners j → B l j r ≠ 0 →
      Path U B d r ls → Path U B d k (l :: ls)

variable {U : Usage C M 0} {B : Table L} {d : Fin K → ℝ} {k : ℕ}

lemma Path.length_lt {ls} (hp : Path U B d k ls) : ls.length < k := by
  induction hp with
  | @start k j hj _ => simpa using Nat.zero_lt_of_lt (U.causal k j hj).1
  | @link k r j _ _ hj hr _ _ ih =>
    have := (U.mem_partners.mp hr).1.trans (U.causal k j hj).1
    simp only [List.length_cons]
    omega

/-- Read support of a collection of gates on ambient rows. -/
def Reads (U : Usage C M 0) (g : ℕ → (Fin K → ℝ) → ℝ) : Prop :=
  ∀ k ≤ K, ∀ x y, (∀ j : Fin K, j.val ∈ U.reads k → x j = y j) → g k x = g k y

/-- Link field of one label. -/
def field (U : Usage C M 0) (B : Table L) (g : ℕ → (Fin K → ℝ) → ℝ)
    (l : Fin L) (z : Fin K → ℝ) (j : Fin K) : ℝ := ∑ r ∈ U.partners j, B l j r * g r z

/-- The gate-independent linear combination of links at each row. -/
def shift (U : Usage C M 0) (B : Table L) (d : Fin K → ℝ) (g : ℕ → (Fin K → ℝ) → ℝ)
    (p : Knobs L) (z : Fin K → ℝ) : Fin K → ℝ :=
  p.1 • d + ∑ l, p.2 l • field U B g l z

/-- Mixed derivative with the source differentiated first. -/
def response (α : List (Fin L)) (f : Knobs L → ℝ) := mixed (source :: α.map axis) f

private lemma gate_step {z : Knobs L → Fin K → ℝ} (hz : ContDiff ℝ ∞ z)
    {g : ℕ → (Fin K → ℝ) → ℝ} (hr : Reads U g) (hk : k ≤ K) (hg : ContDiff ℝ ∞ (g k))
    (hne : response α (fun q => g k (z q)) p ≠ 0) :
    ∃ j : Fin K, j.val ∈ U.reads k ∧ ∃ β : List (Fin L), (∀ i, β.count i ≤ α.count i) ∧
      response β (fun q => z q j) p ≠ 0 := by
  let c (j : Fin K) (q : Knobs L) := fderiv ℝ (g k) (z q) (Pi.single j 1)
  have hc (j) : ContDiff ℝ ∞ (c j) := ((hg.fderiv_right le_rfl).comp hz).clm_apply contDiff_const
  have hcz (j : Fin K) : ContDiff ℝ ∞ (fun q => z q j) := contDiff_pi.mp hz j
  have he : D source (fun q => g k (z q)) = fun q => ∑ j, c j q * D source (fun q => z q j) q := by
    funext q
    change D source (g k ∘ z) q = _
    rw [D_eq (hg.comp hz), fderiv_comp q (hg.differentiable (by simp) _) (hz.differentiable (by simp) _),
      ContinuousLinearMap.comp_apply, congrFun (Training.dual_eq_sum (fderiv ℝ (g k) (z q))) _]
    exact sum_congr rfl fun j _ => by
      rw [D_eq (hcz j), fderiv_apply (hz.differentiable (by simp) q)]
      rfl
  rw [response, mixed, he, mixed_sum (fun j _ => (hc j).mul (smooth_D (hcz j) source))] at hne
  obtain ⟨j, -, hj⟩ := exists_ne_zero_of_sum_ne_zero hne
  obtain ⟨γ, β, hcount, hγ, hβ⟩ := choose_factor (hc j) (smooth_D (hcz j) source) hj
  refine ⟨j, ?_, β, fun i => by
    have := hcount i
    omega, hβ⟩
  by_contra hn
  have heq : c j = fun _ => 0 := by
    funext q
    have hu : (fun t : ℝ => g k (z q + t • Pi.single j (1 : ℝ))) = fun _ => g k (z q) := by
      funext t
      refine hr k hk _ _ fun i hi => ?_
      have hij : i ≠ j := by
        rintro rfl
        contradiction
      simp [hij]
    rw [show c j q = D (Pi.single j 1) (g k) (z q) from (D_eq hg _ _).symm]
    simp only [D, lineDeriv, hu, deriv_const']
  rw [heq, mixed_zero] at hγ
  exact hγ rfl

private lemma link_step {z : Knobs L → Fin K → ℝ} (hz : ContDiff ℝ ∞ z)
    {g : ℕ → (Fin K → ℝ) → ℝ} (hg : ∀ r ≤ K, ContDiff ℝ ∞ (g r))
    {x : Fin K → ℝ} (he : ∀ q, z q = x + shift U B d g q (z q))
    {j : Fin K} (hd : d j = 0) (hne : response α (fun q => z q j) p ≠ 0) :
    ∃ (r : ℕ) (l : Fin L) (β : List (Fin L)), r ∈ U.partners j ∧ B l j r ≠ 0 ∧
      (∀ i, p.2 i = 0 → (l :: β).count i ≤ α.count i) ∧ response β (fun q => g r (z q)) p ≠ 0 := by
  let a (l : Fin L) (q : Knobs L) := q.2 l
  let b (l : Fin L) (r : ℕ) (q : Knobs L) := B l j r * g r (z q)
  let F (l : Fin L) (q : Knobs L) := ∑ r ∈ U.partners j, b l r q
  have ha (l) : ContDiff ℝ ∞ (a l) := (contDiff_apply ℝ ℝ l).comp contDiff_snd
  have hb (l r) (hr : r ∈ U.partners j) : ContDiff ℝ ∞ (b l r) :=
    contDiff_const.mul ((hg r ((U.mem_partners.mp hr).1.trans j.isLt).le).comp hz)
  have hF (l) : ContDiff ℝ ∞ (F l) := ContDiff.sum (hb l)
  have hT (l : Fin L) (_ : l ∈ univ) := (ha l).mul (hF l)
  have heq : (fun q => z q j) = fun q => x j + ∑ l, a l q * F l q := by
    funext q
    exact (congrFun (he q) j).trans (by simp [shift, hd, Finset.sum_apply, a, F, b, field])
  have hd0 : D (source (L := L)) (fun _ => x j) = fun _ => 0 := by
    ext
    simp [D, lineDeriv]
  rw [response, heq, mixed, D_add contDiff_const (ContDiff.sum hT), hd0, D_sum hT] at hne
  simp only [zero_add] at hne
  rw [mixed_sum (fun l hl => smooth_D (hT l hl) source)] at hne
  obtain ⟨l, -, hl⟩ := exists_ne_zero_of_sum_ne_zero hne
  have hda : D source (a l) = fun _ => 0 := by
    ext
    simp [D, lineDeriv, a, source]
  rw [D_mul (ha l) (hF l), hda] at hl
  simp only [zero_mul, add_zero] at hl
  obtain ⟨γ, β, hcount, hγ, hβ⟩ := choose_factor (ha l) (smooth_D (hF l) source) hl
  unfold F at hβ
  rw [D_sum (hb l), mixed_sum (fun r hr => smooth_D (hb l r hr) source)] at hβ
  obtain ⟨r, hr, hne'⟩ := exists_ne_zero_of_sum_ne_zero hβ
  have hgr : ContDiff ℝ ∞ (fun q => g r (z q)) := (hg r ((U.mem_partners.mp hr).1.trans j.isLt).le).comp hz
  have hdb : D source (b l r) = fun q => B l j r * D source (fun q => g r (z q)) q := by
    funext q
    rw [D_eq (hb l r hr), D_eq hgr]
    simp only [b, fderiv_const_mul (hgr.differentiable (by simp) q),
      _root_.smul_apply, smul_eq_mul]
  rw [hdb] at hne'
  obtain ⟨δ, ε, hδε, hδ, hε⟩ := choose_factor contDiff_const (smooth_D hgr source) hne'
  refine ⟨r,l,ε,hr,?_,?_,hε⟩
  · intro hn
    rw [hn, mixed_zero] at hδ
    exact hδ rfl
  · intro i hi
    have := hcount i
    have := hδε i
    rw [List.count_cons]
    by_cases hil : l = i
    · subst l
      have hh := axis_needed (α := γ) hi hγ
      simp only [beq_self_eq_true, ite_true]
      omega
    · simp [hil]
      omega

/-- A nonzero mixed derivative of a smooth triangular response has a labelled read path.
A label at zero needs a separate derivative for every link it contributes. -/
theorem path_of_response_ne {z : Knobs L → Fin K → ℝ} (hz : ContDiff ℝ ∞ z)
    {g : ℕ → (Fin K → ℝ) → ℝ} (hg : ∀ r ≤ K, ContDiff ℝ ∞ (g r)) (hr : Reads U g)
    {x : Fin K → ℝ} (he : ∀ q, z q = x + shift U B d g q (z q)) (hk : k ≤ K)
    (hne : response α (fun q => g k (z q)) p ≠ 0) :
    ∃ ls, Path U B d k ls ∧ ∀ i, p.2 i = 0 → ls.count i ≤ α.count i := by
  induction k using Nat.strong_induction_on generalizing α with
  | _ k ih =>
    obtain ⟨j,hj,β,hβ,hd⟩ := gate_step hz hr hk (hg k hk) hne
    by_cases h : d j = 0
    · obtain ⟨r,l,γ,hjr,hb,hγ,hn⟩ := link_step hz hg he h hd
      have hrk := (U.mem_partners.mp hjr).1.trans (U.causal k j hj).1
      obtain ⟨ls,hs,hc⟩ := ih r hrk (hrk.le.trans hk) hn
      refine ⟨l::ls, .link hj hjr hb hs, fun i hi => ?_⟩
      refine le_trans ?_ ((hγ i hi).trans (hβ i))
      simp only [List.count_cons]
      gcongr
      exact hc i hi
    · exact ⟨[], .start hj h, fun _ _ => Nat.zero_le _⟩

/-- At a Taylor face, a label is either zero or differentiated at least K times. -/
def Face (K : ℕ) (p : Knobs L) (α : List (Fin L)) : Prop := ∀ i, p.2 i = 0 ∨ K ≤ α.count i

end TensorEngine.DyckTracking.PathJet
