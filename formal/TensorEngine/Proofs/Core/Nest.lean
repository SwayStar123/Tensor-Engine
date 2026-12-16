import TensorEngine.Proofs.Core.Gauss
import TensorEngine.Proofs.Core.NestLine

/-! Soundness of nested quadrature and the partition rule shared by both modes. -/
open MeasureTheory ProbabilityTheory Set

noncomputable section

namespace TensorEngine.Core.Interval.Nest

local notation "φ" => gaussianPDFReal 0 1

variable {V M : Ival} {m v : ℝ} {q : Request} {Z : ℕ}

variable {θ : ℕ → ℝ} {g : Inner} {G : ℕ} {box : List Ival}

def point (G : ℕ) (n : ℤ) : ℝ := n / 2 ^ G

lemma point_mono {a b : ℤ} (h : a ≤ b) : point G a ≤ point G b :=
  div_le_div_of_nonneg_right (by exact_mod_cast h) (by positivity)

lemma point_sub (G : ℕ) (a b : ℤ) : point G (b - a) = point G b - point G a :=
  (width_div G a b).symm

lemma bind_ok {α β : Type} {x : Check α} {f : α → Check β} {y : β}
    (h : (x >>= f) = .ok y) : ∃ a, x = .ok a ∧ f a = .ok y := by
  cases x <;> simp_all [Bind.bind, Except.bind]

lemma require_ok {α : Type} {x : Option α} {why : String} {y : α}
    (h : requireSome why x = .ok y) : x = some y := by
  cases x <;> simp_all [requireSome]

lemma map_checked {α β γ : Type} {f : α → Check β} {g : α → γ} {R : γ → β → Prop}
    {l : List α} {L : List β} (h : l.mapM f = .ok L)
    (hf : ∀ a b, f a = .ok b → R (g a) b) : List.Forall₂ R (l.map g) L := by
  induction l generalizing L with
  | nil =>
    obtain rfl : [] = L := by simpa [pure, Except.pure] using h
    exact .nil
  | cons a l ih =>
    rw [List.mapM_cons] at h
    obtain ⟨b, ha, h⟩ := bind_ok h
    obtain ⟨bs, hl, h⟩ := bind_ok h
    obtain rfl := Except.ok.inj h
    exact .cons (hf _ _ ha) (ih hl)

variable {α : Type} {axisName : String} {cellFn : ℤ → ℤ → Check α} {combine : α → α → α}

lemma walk_order {a : ℤ} {ps : List ℤ} {A B : α}
    (h : walk axisName cellFn combine A a ps = .ok B) : a ≤ ps.getLastD a := by
  induction ps generalizing a A with
  | nil => simp
  | cons b ps ih =>
    simp only [walk] at h
    split at h
    · rename_i hab
      split at h
      · rw [List.getLastD_cons]
        exact hab.le.trans (ih h)
      · contradiction
    · contradiction

lemma walk_sound {R : α → ℝ → Prop} {A B : α} {a : ℤ} {ps : List ℤ} {y : ℝ} {f : ℝ → ℝ}
    (h : walk axisName cellFn combine A a ps = .ok B) (ha : R A y)
    (hadd : ∀ {u v x z}, R u x → R v z → R (combine u v) (x + z))
    (hf : ∀ {l r C}, a ≤ l → l < r → r ≤ ps.getLastD a → cellFn l r = .ok C →
      R C (∫ z in point G l..point G r, f z) ∧ IntervalIntegrable f volume (point G l) (point G r)) :
    R B (y + ∫ z in point G a..point G (ps.getLastD a), f z) ∧
    IntervalIntegrable f volume (point G a) (point G (ps.getLastD a)) := by
  induction ps generalizing a A y with
  | nil =>
    obtain rfl : A = B := by simpa [walk] using h
    simpa using ha
  | cons b ps ih =>
    simp only [walk] at h
    split at h
    · rename_i hab
      split at h
      · rename_i L hL
        simp only [List.getLastD_cons] at hf ⊢
        obtain ⟨hm, hi⟩ := hf le_rfl hab (walk_order h) hL
        obtain ⟨hc, hj⟩ := ih h (hadd ha hm) (fun hl => hf (hab.le.trans hl))
        rw [← intervalIntegral.integral_add_adjacent_intervals hi hj, ← add_assoc]
        exact ⟨hc, hi.trans hj⟩
      · contradiction
    · contradiction

lemma piece_sound (hG : G < P) (hθ : InBox box θ) (hm : V.Mem m) (hm' : M.Mem m) (hv : V.Mem v)
    (hi : Integrable (g.fn θ v) (gaussianReal 0 1)) {a b : ℤ} (hab : a < b) {A : Line}
    (h : piece g box V M G a b = some A) :
    Holds (v - m) (∫ z in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, g.fn θ v z * φ z) A := by
  obtain ⟨D, hD, h⟩ := Option.bind_eq_some_iff.mp h
  split at h
  · obtain ⟨Cs, hC, h⟩ := Option.bind_eq_some_iff.mp h
    match Cs with
    | [] | _ :: _ :: _ => contradiction
    | [C] =>
      obtain rfl := Option.some.inj h
      have hbox : InBox (V :: box) (push [v] θ) := by
        rintro (_|i)
        · exact hv
        · exact hθ i
      obtain ⟨F, hF, hc⟩ := cellInt_mem hG hbox hab hC
      obtain rfl : C = F g.k := by simpa using hF
      refine ⟨_, _, (hc g.k (by simp)).1, Ival.mem_zero, ?_⟩
      unfold Inner.fn
      ring
  · obtain ⟨Cs, hC, h⟩ := Option.bind_eq_some_iff.mp h
    match Cs with
    | [] | _ :: _ :: _ => contradiction
    | [C] =>
      obtain ⟨T, hT, h⟩ := Option.bind_eq_some_iff.mp h
      obtain rfl := Option.some.inj h
      have hbox : InBox (M :: box) (push [m] θ) := by
        rintro (_|i)
        · exact hm'
        · exact hθ i
      obtain ⟨F, hF, hc⟩ := cellInt_mem hG hbox hab hC
      obtain rfl : C = F g.k := by simpa using hF
      have hi' := integrable_mul_pdf hi
      have hc' := hc g.k (by simp)
      refine integrated hab.le hi'.intervalIntegrable hc'.2 hc'.1 ?_
      intro z hz
      have hZ : (grid G a b).Mem z := mem_grid hG.le hz
      have ht := value inBox_pdf hZ hT
      rw [denote_pdf] at ht
      let ρ := push [axis] (fun i _ => RJ.const (θ i))
      have hp : ∀ i, JetRel V (ρ i)
          (nth (IJ.const Ival.zero) (variableJet V :: box.map IJ.const) i) := by
        rintro (_|i)
        · exact axis_rel V
        · exact consts hθ V i
      obtain ⟨d, hde, he⟩ := slope (jetRel_const hZ) hp hD hm hv
      have eq (t : ℝ) : (fun i => (ρ i t).v) = push [t] θ := by
        funext i
        cases i <;> rfl
      simp only [eq, RJ.const] at he
      refine ⟨_, Ival.mem_mul hde ht, ?_⟩
      unfold Inner.fn
      rw [he]
      ring

lemma inner_sound {bs : List (ℚ × ℚ)} (hb : Ranges bs θ) (hθ : InBox (ratBox bs) θ)
    (hG : G < P) (hm : V.Mem m) (hm' : M.Mem m) (hv : V.Mem v)
    {ps : List ℤ} {B : Line} (h : inner g bs V M G ps = .ok B) :
    Holds (v - m) (g.mean θ v) B := by
  obtain ⟨n, hu, h1⟩ := bind_ok h
  have hn := require_ok hu
  cases ps with
  | nil => contradiction
  | cons a ps =>
    obtain ⟨l, hl, h2⟩ := bind_ok h1
    obtain ⟨r, hr, hwalk⟩ := bind_ok h2
    have hi : Integrable (g.fn θ v) (gaussianReal 0 1) :=
      (integrable_const (Real.exp n)).mono' (measurable_denote _ _ _).aestronglyMeasurable
        (ae_of_all _ fun z => by simpa using uniform_bound hb hn v z)
    have hF := integrable_mul_pdf hi
    have hbound : ∀ z, |g.fn θ v z| ≤ Real.exp n * Real.exp (0 * |z|) := fun z => by
      simpa using uniform_bound hb hn v z
    obtain ⟨h1, h2⟩ := gaussianTail_sound (require_ok hl)
    obtain ⟨h3, h4⟩ := gaussianTail_sound (require_ok hr)
    rw [Int.cast_neg, neg_div] at h1 h2
    let x := (a : ℝ) / 2 ^ G
    let y := (ps.getLastD a : ℝ) / 2 ^ G
    let L := ∫ z in Iic x, g.fn θ v z * φ z
    let R := ∫ z in Ioi y, g.fn θ v z * φ z
    have hL : |L| ≤ (l : ℝ) / 2 ^ P := (tail_left hF (by positivity) h1 hbound).trans h2
    have hR : |R| ≤ (r : ℝ) / 2 ^ P := (tail_right hF (by positivity) h3 hbound).trans h4
    have hLR : Ival.Mem ⟨-(l + r), l + r⟩ (L + R) := by
      simpa only [Ival.Mem, Ival.MemAt, Int.cast_add, Int.cast_natCast, Int.cast_neg, neg_div, add_div] using
        abs_le.mp ((abs_add_le L R).trans (add_le_add hL hR))
    have he : g.mean θ v = L + R + ∫ z in x..y, g.fn θ v z * φ z := by
      rw [Inner.mean, integral_eq_mul_pdf,
        ← intervalIntegral.integral_Iic_add_Ioi (b := y) hF.integrableOn hF.integrableOn,
        ← intervalIntegral.integral_Iic_sub_Iic (a := x) hF.integrableOn hF.integrableOn]
      unfold L R
      ring
    rw [he]
    exact (walk_sound (R := fun A y => Holds (v - m) y A) (G := G)
      (f := fun z => g.fn θ v z * φ z) hwalk (y := L + R)
      ⟨_, _, hLR, Ival.mem_zero, by ring⟩ (fun u w => u.add w)
      (fun _ hab _ h => ⟨piece_sound hG hθ hm hm' hv hi hab (require_ok h), hF.intervalIntegrable⟩)).1

/-- A constant slope integrates away on a symmetric cell. -/
lemma centered_int {f : ℝ → ℝ} (hf : Measurable f) {a b : ℤ} (hab : a ≤ b) (G : ℕ) {I : Ival} (d : ℝ)
    (h : ∀ v ∈ Icc ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G), I.Mem (f v - d * (v - ((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2))) :
    (flatOf G (b - a) I).Mem (∫ v in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, f v) ∧
    IntervalIntegrable f volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) := by
  let m := ((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2
  let L := fun v => d * (v - m)
  have hlr : (a : ℝ) / 2 ^ G ≤ (b : ℝ) / 2 ^ G := div_le_div_of_nonneg_right (by exact_mod_cast hab) (by positivity)
  have hc : Continuous L := by
    unfold L
    fun_prop
  have hi := intervalIntegrable_of_mem (hf.sub hc.measurable) hlr h
  have hl := hc.intervalIntegrable (μ := volume) ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G)
  have hfi : IntervalIntegrable f volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) := by
    simpa using hi.add hl
  have ht := flatOf_mem hab hi h
  have he : ∫ v in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, L v = 0 := by
    simp [L, intervalIntegral.integral_const_mul, integral_id, m]
    right
    ring
  simp only [Pi.sub_apply] at ht
  rw [intervalIntegral.integral_sub hfi hl, he, sub_zero] at ht
  exact ⟨ht, hfi⟩

lemma window_sound (hθ : InBox (ratBox q.box) θ)
    (hG : G < P) {a b : ℤ} (hab : a < b) {As : List Line}
    (hs : ∀ v, (grid G a b).Mem v →
      List.Forall₂ (Holds (v - ((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2))
        (q.ins.map fun g => g.mean θ (g.ratio * v)) As)
    {I : Ival} (h : window q G a b As = some I) :
    I.Mem (∫ v in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, integrand q θ v) ∧
    IntervalIntegrable (integrand q θ) volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) := by
  obtain ⟨C, hC, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨D, hD, h⟩ := Option.bind_eq_some_iff.mp h
  obtain rfl := Option.some.inj h
  set V := grid G a b
  set M := mid G a b
  let m := ((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2
  have hlr : (a : ℝ) / 2 ^ G ≤ (b : ℝ) / 2 ^ G := div_le_div_of_nonneg_right (by exact_mod_cast hab.le) (by positivity)
  have hm : V.Mem m := mem_grid hG.le (by constructor <;> unfold m <;> linarith)
  have hm' : M.Mem m := ⟨(mid_div hG a b).le, (mid_div hG a b).ge⟩
  apply centered_int (measurable_integrand q θ) hab.le G (center D.d1)
  intro v hv
  have hv' : V.Mem v := mem_grid hG.le hv
  have hAs := hs v hv'
  obtain ⟨ρ, he, hρ, hj⟩ := lines hm' hAs hθ V
  have hc := value hρ hm' hC
  obtain ⟨d, hd, hd'⟩ := slope (axis_rel V) hj hD hm hv'
  simp only [he, axis] at hd'
  unfold integrand
  rw [hd']
  exact centered_mem hc hd (Ival.memAt_sub hv' hm')

lemma cell_sound (hb : Ranges q.box θ) (hθ : InBox (ratBox q.box) θ)
    (hG : G < P) (hZ : Z < P) {a b : ℤ} {pts : List ℤ} (hab : a < b)
    {I : Ival} (h : cell q G Z pts a b = .ok I) :
    I.Mem (∫ v in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, integrand q θ v) ∧
    IntervalIntegrable (integrand q θ) volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G) := by
  obtain ⟨As, hs, h⟩ := bind_ok h
  refine window_sound hθ hG hab (fun v hv => ?_) (require_ok h)
  let m := ((a : ℝ) / 2 ^ G + b / 2 ^ G) / 2
  have hlr : (a : ℝ) / 2 ^ G ≤ (b : ℝ) / 2 ^ G := div_le_div_of_nonneg_right (by exact_mod_cast hab.le) (by positivity)
  have hm : (grid G a b).Mem m := mem_grid hG.le (by constructor <;> unfold m <;> linarith)
  have hm' : (mid G a b).Mem m := ⟨(mid_div hG a b).le, (mid_div hG a b).ge⟩
  refine map_checked (g := fun g : Inner => g.mean θ (g.ratio * v)) (R := Holds (v - m)) hs
    (fun _ _ h => ?_)
  split at h
  · rename_i hr
    simpa [hr] using inner_sound hb hθ hZ hm hm' hv h
  · contradiction

/-- A prepared block encloses each outer cell within its endpoints. -/
def SoundRule (q : Request) (θ : ℕ → ℝ) (G : ℕ) (rule : Rule) : Prop :=
  ∀ {start : ℤ} {p : Block} {f : Cell}, rule start p = .ok f →
    ∀ {a b : ℤ} {C : Ival}, start ≤ a → a < b → b ≤ p.stops.getLastD start → f a b = .ok C →
      C.Mem (∫ v in point G a..point G b, integrand q θ v) ∧
      IntervalIntegrable (integrand q θ) volume (point G a) (point G b)

lemma blocks_sound {rule : Rule} (hr : SoundRule q θ G rule)
    {ps : List Block} {a : ℤ} {A C : Ival} {y : ℝ}
    (h : blocks rule A a ps = .ok C) (ha : A.Mem y) :
    C.Mem (y + ∫ v in point G a..point G (lastStop a ps), integrand q θ v) ∧
    IntervalIntegrable (integrand q θ) volume (point G a) (point G (lastStop a ps)) := by
  induction ps generalizing a A y with
  | nil =>
    obtain rfl : A = C := by simpa [blocks] using h
    simpa [lastStop] using ha
  | cons p ps ih =>
    simp only [blocks] at h
    obtain ⟨f, hf, h1⟩ := bind_ok h
    obtain ⟨D, hD, h2⟩ := bind_ok h1
    obtain ⟨hm, hi⟩ := walk_sound (R := Ival.Mem) (f := integrand q θ) hD ha
      (fun hu hv => Ival.memAt_add hu hv) (hr hf)
    obtain ⟨hc, hj⟩ := ih h2 hm
    rw [lastStop, ← intervalIntegral.integral_add_adjacent_intervals hi hj, ← add_assoc]
    exact ⟨hc, hi.trans hj⟩

lemma assemble (hθ : Ranges q.box θ) (hu : q.ins.all (fun g => (g.uniform q.box).isSome))
    {a b : ℤ} {L R C : Ival} (hL : tail q false ((a : ℚ) / 2 ^ G) = some L)
    (hR : tail q true ((b : ℚ) / 2 ^ G) = some R)
    (hc : C.Mem (∫ v in (a : ℝ) / 2 ^ G..(b : ℝ) / 2 ^ G, integrand q θ v))
    (hi : IntervalIntegrable (integrand q θ) volume ((a : ℝ) / 2 ^ G) ((b : ℝ) / 2 ^ G)) :
    (∀ g ∈ q.ins, ∀ v, Integrable (g.fn θ v) (gaussianReal 0 1)) ∧
    Integrable (integrand q θ) ∧ ((L.add C).add R).Mem (∫ v, integrand q θ v) := by
  have hl := tail_sound hθ hL
  have hr := tail_sound hθ hR
  simp only [side, Bool.false_eq_true, ite_false, ite_true, Rat.cast_div, Rat.cast_intCast,
    Rat.cast_pow, Rat.cast_ofNat] at hl hr
  have hj := (hi.1.union hr.1).mono_set Ioi_subset_Ioc_union_Ioi
  have hf := hl.1.union hj
  rw [Iic_union_Ioi, integrableOn_univ] at hf
  refine ⟨?_, hf, ?_⟩
  · intro g hg v
    obtain ⟨n, hn⟩ := Option.isSome_iff_exists.mp (List.all_eq_true.mp hu g hg)
    exact (integrable_const (Real.exp n)).mono' (measurable_denote _ _ _).aestronglyMeasurable
      (ae_of_all _ fun z => by simpa using uniform_bound hθ hn v z)
  · have hsum := Ival.memAt_add (Ival.memAt_add hl.2 hc) hr.2
    rw [← intervalIntegral.integral_Iic_sub_Iic hl.1 hf.integrableOn, add_sub_cancel,
      intervalIntegral.integral_Iic_add_Ioi hf.integrableOn hr.1] at hsum
    exact hsum

lemma integrateWith_sound {rule : Rule} {a : ℤ} {ps : List Block} {I : Ival}
    (h : integrateWith q G Z rule a ps = .ok I) (hθ : Ranges q.box θ)
    (hr : G < P → Z < P → SoundRule q θ G rule) :
    (∀ g ∈ q.ins, ∀ v, Integrable (g.fn θ v) (gaussianReal 0 1)) ∧
    Integrable (integrand q θ) ∧ I.Mem (∫ v, integrand q θ v) := by
  unfold integrateWith at h
  simp only at h
  split at h
  · contradiction
  rename_i hG
  split at h
  · contradiction
  split at h
  · contradiction
  split at h
  · contradiction
  split at h
  · contradiction
  rename_i hu
  obtain ⟨L, hL, h1⟩ := bind_ok h
  obtain ⟨R, hR, h2⟩ := bind_ok h1
  obtain ⟨C, hC, h3⟩ := bind_ok h2
  obtain rfl := Except.ok.inj h3
  obtain ⟨hc, hi⟩ := blocks_sound (hr (by omega) (by omega)) hC Ival.mem_zero
  rw [zero_add] at hc
  exact assemble hθ (by simpa [Option.isSome_iff_ne_none] using hu) (require_ok hL) (require_ok hR) hc hi

/-- All Gaussian slots and the outer program are integrable, and the answer encloses the nested integral. -/
theorem integrate_sound {a : ℤ} {ps : List Block} {I : Ival} (h : integrate q G Z a ps = .ok I)
    (hθ : Ranges q.box θ) (h0 : ∀ i, q.box.length ≤ i → θ i = 0) :
    (∀ g ∈ q.ins, ∀ v, Integrable (g.fn θ v) (gaussianReal 0 1)) ∧
    Integrable (integrand q θ) ∧ I.Mem (∫ v, integrand q θ v) := by
  apply integrateWith_sound h hθ
  intro hG hZ start p f hf
  obtain rfl := Except.ok.inj hf
  intro a b C _ hab _ hc
  exact cell_sound hθ (inBox_ratBox hθ h0) hG hZ hab hc

end TensorEngine.Core.Interval.Nest
