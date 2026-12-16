/- The point-to-network tie (O34): at every LP point `y`, the network the engine's rules describe there (each weight
   its base constant times n^(σ_y + α_y + its fixed factor), `Prog.weightAt`) is `compile`'s program at x* run with its
   base constants moved by `gaugeGain` (`network_at`), the program `ub_lift` lifts. -/
import TensorEngine.Proofs.Core.NetsorLift

noncomputable section

namespace TensorEngine.Core.Netsor

open TensorEngine.Programs TensorEngine.Solver TensorEngine.Rules TensorEngine.Core.Cert

variable {c : Cert} {p : Prog}

/-- Where `compile` reads parameter `q`'s gauge at its op `g` (`gauge`), `gaugeForm` exists and is that gauge at `x*`
    less its fixed factor's constant. -/
theorem gaugeForm_gauge {q : String} {g : GOp} {a : ℚ} (hg : c.ops.find? (·.param == some q) = some g)
    (ha : gauge c g q = .ok a) : ∃ f, gaugeForm c q = some f ∧ (a : ℝ) = evalR f (solved c) + fixedFactor c g := by
  simp only [gaugeForm, hg, Option.bind_eq_bind, Option.bind_some]
  simp only [gauge] at ha
  cases hs : varOf c "sigma" q with
  | none => simp [hs] at ha
  | some s =>
    simp only [hs, Option.bind_some] at ha ⊢
    unfold factor at ha
    unfold fixedFactor
    rcases hfac : g.factor with _ | _ | e
    · simp only [hfac] at ha ⊢
      cases ha
      simp [evalR, solved]
    · simp only [hfac] at ha ⊢
      cases hal : varOf c "alpha" g.out with
      | none => simp [hal, Functor.map, Except.map, throw, throwThe, MonadExceptOf.throw] at ha
      | some al =>
        simp only [hal] at ha ⊢
        cases ha
        simp [evalR, solved]
    · simp only [hfac] at ha ⊢
      cases hal : along c e with
      | none => simp [hal, Option.elim, throw, throwThe, MonadExceptOf.throw] at ha
      | some v =>
        simp only [hal, Option.elim] at ha
        cases ha
        simp [evalR, solved]

/-- With distinct parameters, parameter `q`'s first op is the one op reading it. -/
theorem find?_param {l : List GOp} (hl : (l.filterMap (·.param)).Nodup) {g : GOp} (hg : g ∈ l) {q : String}
    (hq : g.param = some q) : l.find? (·.param == some q) = some g := by
  induction l with
  | nil => cases hg
  | cons x l ih =>
    rcases List.mem_cons.1 hg with rfl | hg
    · simp [hq]
    cases hx : x.param with
    | none =>
      simp only [List.filterMap_cons, hx] at hl
      rw [List.find?_cons_of_neg (by simp [hx])]
      exact ih hl hg
    | some b =>
      simp only [List.filterMap_cons, hx] at hl
      have hb : b ≠ q := fun h => (List.nodup_cons.1 hl).1 (h ▸ List.mem_filterMap.2 ⟨g, hg, hq⟩)
      rw [List.find?_cons_of_neg (by simpa [hx] using hb)]
      exact ih (List.nodup_cons.1 hl).2 hg

/-- Op `g` reads its weight scale (`Prog.Forward`, `Prog.vjp`): a linear op, a drawn bias or a norm with a drawn or
    undrawn gain. -/
def Weighs (g : GOp) : Prop :=
  kindOf g = "linear" ∨ (kindOf g = "bias" ∧ Protocol.str g.fields "law" "-" = "gaussian") ∨
    (kindOf g = "norm" ∧ g.param ≠ none ∧
      (Protocol.str g.fields "law" "-" = "gaussian" ∨ Protocol.str g.fields "law" "-" = "undrawn"))

/-- A compiled op that reads its weight reads a base constant of the program with a gauge. -/
theorem compile_weighs (hc : compile c = .ok p) {g : GOp} (hg : g ∈ c.ops) (hw : Weighs g) :
    ∃ q a, g.param = some q ∧ q ∈ p.params ∧ gauge c g q = .ok a := by
  obtain ⟨-, -, sF, r, t0, s, hf, -, -, -, hB, hp⟩ := compile_spec hc
  have hle := (hB (Wts.zero 0)).le
  have hpar : ∀ {q}, q ∈ sF.prog.params → q ∈ p.params := fun h => by
    rw [hp]
    exact hle.params.subset h
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 hg
  have hzero : Protocol.str g.fields "kind" "" = "bias" → Protocol.str g.fields "law" "-" = "zero" → False :=
    fun hk hl => by simp [Weighs, kindOf, hk, hl] at hw
  cases hf.done j g (List.getElem?_eq_some_iff.1 hj).1 hj with
  | act _ h2 => simp [Weighs, kindOf, h2] at hw
  | biasOut _ h2 _ h4 => exact (hzero h2 h4).elim
  | biasZero _ _ h3 h4 => exact (hzero h3 h4).elim
  | biasDrawn h1 _ _ _ h5 _ h7 => exact ⟨_, _, h1, hpar h7, h5⟩
  | input h1 _ _ _ _ _ h7 h8 => exact ⟨_, _, h1, hpar h8, h7⟩
  | square h1 _ _ _ _ h6 _ _ _ _ h11 => exact ⟨_, _, h1, hpar h11, h6⟩
  | readout h =>
    obtain ⟨q, -, -, h1, -, -, -, -, h6, -, -, -, -, -, h12, -⟩ := h
    exact ⟨_, _, h1, hpar h12, h6⟩
  | norm h1 _ _ _ _ _ _ _ _ _ h11 _ _ =>
    cases h11 with
    | none h => simp [Weighs, kindOf, h1, h] at hw
    | zero h l => simp [Weighs, kindOf, h1, l] at hw
    | undrawn h l g m => exact ⟨_, _, h, hpar m, g⟩
    | gaussian h l g m => exact ⟨_, _, h, hpar m, g⟩

/-- Op `g`'s weight scale at the LP point `y` and width `n`, as the engine's rules give it there: its base constant times
    n^(σ_y + α_y + its fixed factor). -/
def Prog.weightAt (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) (n : ℕ) (g : GOp) (q : String) : ℝ :=
  μ.κ (p.params.idxOf q) * (n : ℝ) ^ (evalR ((gaugeForm c q).getD []) y + fixedFactor c g)

/-- At width `n ≥ 1`, a compiled op's weight in the program with base constants moved by `gaugeGain` is its weight at
    `y`. -/
theorem Prog.weight_gaugeGain (hc : compile c = .ok p) {g : GOp} (hg : g ∈ c.ops) (hw : Weighs g) (y : ℕ → ℝ)
    (μ : Model) {n : ℕ} (hn : 0 < n) :
    p.weight c (μ.scaleκ (gaugeGain c p y n)) n g (g.param.getD "") = p.weightAt c μ y n g (g.param.getD "") := by
  obtain ⟨q, a, hq, hmem, ha⟩ := compile_weighs hc hg hw
  obtain ⟨f, hf, hfa⟩ := gaugeForm_gauge (find?_param (compile_spec hc).2.1 hg hq) ha
  have hgo : gaugeOf c p (p.params.idxOf q) = f := by
    simp [gaugeOf, List.getElem?_idxOf hmem, hf]
  have hn' : (0 : ℝ) < n := Nat.cast_pos.2 hn
  rw [hq, Option.getD_some]
  unfold Prog.weight Prog.weightAt
  show gaugeGain c p y n (p.params.idxOf q) * μ.κ _ * _ = _
  unfold gaugeGain
  rw [gaugeAt_ok c g q ha, hgo, hf, Option.getD_some, max_eq_left hn, hfa]
  rw [mul_comm _ (μ.κ _), mul_assoc, ← Real.rpow_add hn']
  ring_nf

/-- `compile`'s readout is on the μP gauge. -/
theorem compile_readout_gauge (hc : compile c = .ok p) {g : GOp} {q : String} (h : readoutOf c g q) :
    gauge c g q = .ok (-1) := by
  obtain ⟨hg, hk, hq, hpin, hpout⟩ := h
  obtain ⟨-, -, sF, r, t0, s, hf, -⟩ := compile_spec hc
  obtain ⟨j, hj⟩ := List.mem_iff_getElem?.1 hg
  cases hf.done j g (List.getElem?_eq_some_iff.1 hj).1 hj with
  | act _ h2 => simp [kindOf, h2] at hk
  | biasOut _ h2 => simp [kindOf, h2] at hk
  | biasZero _ _ h3 => simp [kindOf, h3] at hk
  | biasDrawn _ _ h3 => simp [kindOf, h3] at hk
  | input _ _ _ h4 => simp [sizeAt_ok c g "pin" h4] at hpin
  | square _ _ _ _ h5 => simp [sizeAt_ok c g "pout" h5] at hpout
  | readout h =>
    obtain ⟨q', -, -, h1, -, -, -, -, h6, -⟩ := h
    obtain rfl : q' = q := Option.some.inj (h1.symm.trans hq)
    exact h6
  | norm h1 => simp [kindOf, h1] at hk

/-- The move `gaugeGain` is the abc rescaling with draws unscaled (τ = 1) and rates kept (η' = η) in `BwdClass`, the
    class `ub_lift` lifts over, and its model is `network_at`'s. -/
theorem gaugeGain_bwdClass (c : Cert) (p : Prog) (μ : Model) (y : ℕ → ℝ) :
    BwdClass μ (fun n => (μ.scaleκ (gaugeGain c p y n)).κ) (fun _ => μ.η) (fun _ _ => 1) (gaugeGain c p y) where
  pos n q := Real.rpow_pos_of_pos (by exact_mod_cast Nat.lt_of_lt_of_le one_pos (le_max_right n 1)) _
  κ _ _ := mul_one _
  η _ _ := by simp

variable (μ : Model) {n : ℕ} (W : Idx (p.matrices μ) n → ℝ)

/-- A norm's gain row reads the weight scales only where the norm has a drawn or undrawn gain. -/
theorem Prog.normGain_congr {w w' : GOp → String → ℝ} {g : GOp} {q : String}
    (h : g.param ≠ none ∧ (Protocol.str g.fields "law" "-" = "gaussian" ∨ Protocol.str g.fields "law" "-" = "undrawn") →
      w g q = w' g q) : p.normGain μ W w g q = p.normGain μ W w' g q := by
  funext i
  unfold Prog.normGain
  by_cases hp : g.param = none
  · simp [hp]
  · by_cases hl : Protocol.str g.fields "law" "-" = "gaussian"
    · simp [hp, hl, h ⟨hp, Or.inl hl⟩]
    · by_cases hu : Protocol.str g.fields "law" "-" = "undrawn"
      · simp [hp, hl, hu, h ⟨hp, Or.inr hu⟩]
      · simp [hp, hl, hu]

/-- `Prog.Forward` reads the weight scales only where the op `Weighs`. -/
theorem Prog.forward_congr {w w' : GOp → String → ℝ} {g : GOp} {t q : String} {i : Fin n}
    (h : Weighs g → w g q = w' g q) : p.Forward c μ W w g t q i ↔ p.Forward c μ W w' g t q i := by
  unfold Prog.Forward
  split
  · rfl
  · rename_i hk
    by_cases hl : Protocol.str g.fields "law" "-" = "gaussian"
    · rw [h (Or.inr (Or.inl ⟨hk, hl⟩))]
    · simp only [hl, ite_false]
  · rename_i hk
    rw [h (Or.inl hk)]
  · rename_i hk
    rw [Prog.normGain_congr μ W (fun hw => h (Or.inr (Or.inr ⟨hk, hw⟩)))]
  · rfl

/-- `Prog.vjp` reads the weight scales only where the op `Weighs`. -/
theorem Prog.vjp_congr {w w' : GOp → String → ℝ} (ρ : ℚ) {g : GOp} {t q : String} {i : Fin n}
    (h : Weighs g → w g q = w' g q) : p.vjp c μ W w ρ g t q i = p.vjp c μ W w' ρ g t q i := by
  unfold Prog.vjp
  split
  · rfl
  · rfl
  · rename_i hk
    rw [h (Or.inl hk)]
  · rename_i hk
    rw [Prog.normGain_congr μ W (fun hw => h (Or.inr (Or.inr ⟨hk, hw⟩)))]
  · rfl

/-- **The point-to-network tie.** At every LP point `y`, width and draw, the init forward and backward pass of the
    network the engine's rules describe at `y` (each op's weight `Prog.weightAt`: its base constant times
    n^(σ_y + α_y + its fixed factor)) is `compile`'s program run with its base constants moved by `gaugeGain` (rates
    kept at x*): each forward row solves its op's `Ops` equation at those weights, and each gradient row is the sum of
    its consumers' VJPs at those weights, read with the readout's normalisation at x* (the μP gauge -1). Every op is
    plain, a forward row, the readout or its zero bias, and only the latter two are loss ops, as in `compile_sound`.
    Verifies that the rescaled program `ub_lift` lifts (`gaugeGain_bwdClass`) is the engine's network at every point,
    not only at x*. -/
theorem network_at (hc : compile c = .ok p) (y : ℕ → ℝ) :
    (∀ g ∈ c.ops, ∀ t, g.ins = [t] → (p.rows.any fun r => r.tensor == g.out && !r.backward) → ∀ i,
      p.Forward c (μ.scaleκ (gaugeGain c p y n)) W (p.weightAt c μ y n) g t (g.param.getD "") i) ∧
    ∃ g₀ q₀, readoutOf c g₀ q₀ ∧ gauge c g₀ q₀ = .ok (-1) ∧ (∀ g ∈ c.ops, Guarded g) ∧
      (∀ g ∈ c.ops, g = g₀ ∨ (p.rows.any fun r => r.tensor == g.out && !r.backward) = true ∨ ZeroBias g g₀) ∧
      (∀ g ∈ c.ops, g.loss = true → g = g₀ ∨ ZeroBias g g₀) ∧ ∀ t, (p.rows.any fun r => r.tensor == t && r.backward) →
        ∀ i, p.val (μ.scaleκ (gaugeGain c p y n)) W t true i = ((c.ops.filter (·.ins.contains t)).map fun g =>
          p.vjp c (μ.scaleκ (gaugeGain c p y n)) W (p.weightAt c μ y n) (gaugeAt c g₀ q₀) g t (g.param.getD "")
            i).sum := by
  set μy := μ.scaleκ (gaugeGain c p y n)
  obtain ⟨hF, g₀, q₀, hro, hgd, hcov, hloss, hB⟩ := compile_sound c p μy W hc
  refine ⟨fun g hg t ht hrow i => ?_, g₀, q₀, hro, compile_readout_gauge hc hro, hgd, hcov, hloss,
    fun t hrow i => ?_⟩
  · exact (Prog.forward_congr μy W fun hw => Prog.weight_gaugeGain hc hg hw y μ i.pos).1 (hF g hg t ht hrow i)
  · rw [hB t hrow i]
    refine congrArg List.sum (List.map_congr_left fun g hg => ?_)
    exact Prog.vjp_congr μy W _ fun hw => Prog.weight_gaugeGain hc (List.mem_filter.1 hg).1 hw y μ i.pos

end TensorEngine.Core.Netsor
