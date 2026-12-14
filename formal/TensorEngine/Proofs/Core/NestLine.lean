import TensorEngine.Proofs.Core.Cell
import TensorEngine.Proofs.Core.NestTail

open MeasureTheory ProbabilityTheory Set

noncomputable section
namespace TensorEngine.Core.Interval.Nest

variable {V M : Ival} {m v : ℝ}

def path (x : ℝ → RJ) (ρ : ℕ → ℝ → RJ) : Ops (ℝ → RJ) :=
  { jetOps (fun _ => 0) with var := x, param := ρ }

lemma path_sound {x : ℝ → RJ} {ρ : ℕ → ℝ → RJ} {X : IJ} {B : List IJ}
    (hx : JetRel V x X) (hρ : ∀ i, JetRel V (ρ i) (nth (IJ.const Ival.zero) B i)) :
    Ops.Sound (JetRel V) (path x ρ) (jets X B) :=
  { jet_sound (X := V) (box := []) (ρ := fun _ => 0) (by rintro (_|i) <;> exact Ival.mem_zero)
    with var := hx, param := hρ }

lemma path_value {x : ℝ → RJ} {ρ : ℕ → ℝ → RJ} (u : ℝ) :
    Ops.Sound (fun f a => (f u).v = a) (path x ρ) (valOps (fun i => (ρ i u).v) (x u).v) :=
  { jet_val (fun i => (ρ i u).v) u with var := rfl, param := fun _ => rfl }

def axis (t : ℝ) : RJ := ⟨t, 1, 0⟩

lemma axis_rel (V : Ival) : JetRel V axis (variableJet V) :=
  (jet_sound (X := V) (box := []) (ρ := fun _ => 0) (by rintro (_|i) <;> exact Ival.mem_zero)).var

lemma secant {f : ℝ → RJ} {A : IJ} (hf : JetRel V f A) (hm : V.Mem m) (hv : V.Mem v) :
    ∃ d, A.d1.Mem d ∧ (f v).v = (f m).v + d * (v - m) := by
  have aux : ∀ a b, V.Mem a → V.Mem b → a < b →
      ∃ d, A.d1.Mem d ∧ (f b).v - (f a).v = d * (b - a) := by
    intro a b ha hb hab
    have h : ∀ x ∈ Icc a b, V.Mem x := fun x hx => ⟨ha.1.trans hx.1, hx.2.trans hb.2⟩
    obtain ⟨x, hx, he⟩ := exists_hasDerivAt_eq_slope (fun t => (f t).v) (fun t => (f t).d1) hab
      (fun t ht => (hf t (h t ht)).2.1.continuousAt.continuousWithinAt)
      (fun t ht => (hf t (h t (Ioo_subset_Icc_self ht))).2.1)
    exact ⟨_, (hf x (h x (Ioo_subset_Icc_self hx))).1.2.1, ((eq_div_iff (sub_ne_zero.mpr hab.ne')).mp he).symm⟩
  rcases lt_trichotomy m v with h|rfl|h
  · obtain ⟨d, hd, he⟩ := aux m v hm hv h
    exact ⟨d, hd, by linarith⟩
  · exact ⟨_, (hf m hm).1.2.1, by ring⟩
  · obtain ⟨d, hd, he⟩ := aux v m hv hm h
    exact ⟨d, hd, by linarith⟩

lemma slope {x : ℝ → RJ} {ρ : ℕ → ℝ → RJ} {X A : IJ} {B : List IJ} {p : List Instr} {k : ℕ}
    (hx : JetRel V x X) (hρ : ∀ i, JetRel V (ρ i) (nth (IJ.const Ival.zero) B i))
    (h : output (jets X B) p k = some A) (hm : V.Mem m) (hv : V.Mem v) :
    let F := fun t => denote p k (fun i => (ρ i t).v) (x t).v
    ∃ d, A.d1.Mem d ∧ F v = F m + d * (v - m) := by
  obtain ⟨St, hSt, rfl⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨st, hs, hr⟩ := Ops.slot_rel (path_sound hx hρ) hSt
  have hval (t : ℝ) : denote p k (fun i => (ρ i t).v) (x t).v = ((path x ρ).slot st p.length k t).v := by
    obtain ⟨s, h⟩ := valOps_run (fun i => (ρ i t).v) (x t).v p [] 0
    obtain ⟨s', hs', he⟩ := Ops.slot_rel (path_value t) h
    rw [hs] at hs'
    obtain rfl := Option.some.inj hs'
    simpa only [denote, h, Option.elim_some] using (he k).symm
  simpa only [hval] using secant (hr k) hm hv

lemma consts {box : List Ival} {θ : ℕ → ℝ} (h : InBox box θ) (V : Ival) (i : ℕ) :
    JetRel V (fun _ => RJ.const (θ i)) (nth (IJ.const Ival.zero) (box.map IJ.const) i) := by
  have e : nth (IJ.const Ival.zero) (box.map IJ.const) i = IJ.const (nth Ival.zero box i) := by
    clear h
    induction box generalizing i with
    | nil => rfl
    | cons b l ih =>
      cases i with
      | zero => rfl
      | succ i => exact ih i
  rw [e]
  exact jetRel_const (h i)

lemma value {box : List Ival} {θ : ℕ → ℝ} {p : List Instr} {k : ℕ} {C : Ival} (hθ : InBox box θ)
    (hx : V.Mem v) (h : output (ivalOps box V) p k = some C) : C.Mem (denote p k θ v) := by
  obtain ⟨St, hSt, rfl⟩ := Option.map_eq_some_iff.mp h
  obtain ⟨st, hs, hr⟩ := Ops.slot_rel (ival_sound hθ hx) hSt
  simpa only [denote, hs, Option.elim_some] using hr k

/-- A secant through the target value. The intercept absorbs both Gaussian tails. -/
def Holds (δ y : ℝ) (A : Line) := ∃ c d : ℝ, A.c.Mem c ∧ A.d.Mem d ∧ y = c + d * δ

lemma Holds.add {δ y w : ℝ} {A B : Line} (ha : Holds δ y A) (hb : Holds δ w B) :
    Holds δ (y + w) ⟨A.c.add B.c, A.d.add B.d⟩ := by
  obtain ⟨c, d, hc, hd, rfl⟩ := ha
  obtain ⟨u, t, hu, ht, rfl⟩ := hb
  exact ⟨_, _, Ival.memAt_add hc hu, Ival.memAt_add hd ht, by ring⟩

/-- Integrate a secant without differentiating under the integral sign. -/
lemma integrated {a b : ℤ} {G : ℕ} (hab : a ≤ b) {F U : ℝ → ℝ} {C D : Ival} {δ : ℝ}
    (hf : IntervalIntegrable F volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G))
    (hu : IntervalIntegrable U volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G))
    (hc : C.Mem (∫ z in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, U z))
    (hd : ∀ z ∈ Icc ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G), ∃ d, D.Mem d ∧ F z = U z + d * δ) :
    Holds δ (∫ z in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, F z) ⟨C, flatOf G (b - a) D⟩ := by
  have hlr : (a : ℝ) / 2 ^ G ≤ (b : ℝ) / 2 ^ G := div_le_div_of_nonneg_right (by exact_mod_cast hab) (by positivity)
  by_cases he : δ = 0
  · have eq := intervalIntegral.integral_congr (μ := volume) (a := (a : ℝ) / 2 ^ G) (b := (b : ℝ) / 2 ^ G) (f := F)
      (g := U) (by
        rw [uIcc_of_le hlr]
        intro z hz
        obtain ⟨_, _, h⟩ := hd z hz
        simpa [he] using h)
    obtain ⟨d, h, _⟩ := hd _ (left_mem_Icc.mpr hlr)
    exact ⟨_, _, hc, flatOf_mem (f := fun _ => d) hab intervalIntegrable_const (fun _ _ => h), by simpa [he]⟩
  let f := fun z => (F z - U z) / δ
  have hf' : ∀ z ∈ Icc ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G), D.Mem (f z) := by
    intro z hz
    obtain ⟨d, h, e⟩ := hd z hz
    simpa [f, e, he] using h
  have hi := (hf.sub hu).div_const δ
  refine ⟨_, _, hc, flatOf_mem hab hi hf', ?_⟩
  rw [intervalIntegral.integral_div, intervalIntegral.integral_sub hf hu, div_mul_cancel₀ _ he]
  ring

lemma lines (hm : M.Mem m) {ys : List ℝ} {As : List Line} (hs : List.Forall₂ (Holds (v - m)) ys As)
    {box : List Ival} (hθ : InBox box θ) (V : Ival) :
    ∃ ρ : ℕ → ℝ → RJ, (fun i => (ρ i v).v) = push ys θ ∧
      InBox (As.map Line.c ++ box) (fun i => (ρ i m).v) ∧
      ∀ i, JetRel V (ρ i) (nth (IJ.const Ival.zero) (As.map (·.jet (V.sub M)) ++ box.map IJ.const) i) := by
  induction hs with
  | nil => exact ⟨fun i _ => RJ.const (θ i), rfl, hθ, consts hθ V⟩
  | @cons y A ys As h _ ih =>
    obtain ⟨c, d, hc, hd, rfl⟩ := h
    obtain ⟨ρ, he, hb, hj⟩ := ih
    let l := fun x => (⟨c + d * (x-m), d, 0⟩ : RJ)
    refine ⟨push [l] ρ, ?_, ?_, ?_⟩
    · funext i
      cases i with
      | zero => rfl
      | succ i => exact congrFun he i
    · rintro (_|i)
      · change A.c.Mem (c + d * (m-m))
        simpa
      · exact hb i
    · rintro (_|i)
      · change JetRel V l (A.jet (V.sub M))
        intro x hx
        refine ⟨⟨Ival.memAt_add hc (Ival.mem_mul hd (Ival.memAt_sub hx hm)), hd, Ival.mem_zero⟩, ?_, ?_⟩
        · exact (((hasDerivAt_id' x).sub_const m).const_mul d |>.const_add c).congr_deriv (by simp [l])
        · exact (hasDerivAt_const _ _).congr_deriv (by simp [l])
      · exact hj i

def center (D : Ival) : ℝ := (((D.lo + D.hi) >>> 1 : ℤ) : ℝ) / 2 ^ P

lemma centered_mem {C D H : Ival} {c d h : ℝ} (hc : C.Mem c) (hd : D.Mem d) (hh : H.Mem h) :
    (centered C D H).Mem (c + d * h - center D*h) := by
  rw [show c + d * h - center D*h = c + (d-center D)*h by ring]
  exact Ival.memAt_add hc (Ival.mem_mul (Ival.memAt_sub hd ⟨le_rfl, le_rfl⟩) hh)

end TensorEngine.Core.Interval.Nest
