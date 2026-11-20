/- Non-vacuity of the mixing reads' init obligations (`Kinds/Mix.lean`, `Kinds/Sinkhorn.lean`) on the Gaussian
   witness space: pool, depth_read and attend over growing outputs with random weights (softmaxes of Gaussian logits
   or of the inputs themselves) on Gaussian values of exponent width¹, and sinkhorn over a growing batch of Gaussian
   logits, each certificate computed. -/
import TensorEngine.AbsInt.GaussInputs
import TensorEngine.AbsInt.Kinds.Softmax
import TensorEngine.AbsInt.Pre.Mix
import TensorEngine.AbsInt.Pre.Sinkhorn

namespace TensorEngine.AbsInt

open Rules Exp MeasureTheory Pre

/-- `a × b × c` entries laid out row-major. -/
noncomputable def ix3 (a b c : ℕ) : Fin a × Fin b × Fin c ≃ Fin (a * (b * c)) :=
  (Equiv.prodCongr (Equiv.refl _) finProdFinEquiv).trans finProdFinEquiv

/-- The pool witness's input size: `⌈N⌉` lanes of 4 positions of 2 channels. -/
noncomputable abbrev poolD : ℝ → ℕ := fun N => ⌈N⌉₊ * (4 * (1 + 1))

/-- The pool witness's layouts (row-major) and bias (`s` at slot `s` of a block). -/
noncomputable def poolVix (N : ℝ) : Fin ⌈N⌉₊ × Fin 4 × Fin (1 + 1) ≃ Fin (poolD N) :=
    ix3 ⌈N⌉₊ 4 (1 + 1)

noncomputable def poolOix (N : ℝ) : Fin ⌈N⌉₊ × Fin (4 / 2) × Fin 1 ≃ Fin (⌈N⌉₊ * 2) :=
  (ix3 ⌈N⌉₊ (4 / 2) 1).trans (finCongr (by norm_num))

noncomputable def poolBias (N : ℝ) (_ : WΩ) (t : Fin ⌈N⌉₊ × Fin 2 × Fin (1 + 1)) : ℝ := (t.2.1 : ℕ)

/-- The pool witness node: `Ops.poolOverlap` over `⌈N⌉` lanes of 4 positions, blocks of 2, 1 + 1 channels (2 blocks
    out per lane, block 0 masking its previous slots), with `poolBias`. -/
noncomputable def poolWitness : Node WΩ :=
  { op := ⟨{ kind := "pool", block := some Exp.one }, [0, 1], none, {}⟩
    exec := poolOverlapExec wdim (fun _ => 4) (fun _ => 2) (fun _ => 1) poolD (fun N => ⌈N⌉₊ * 2) poolVix poolOix
      poolBias
    κ := convexκ fun a => if a = 0 then 4 else 0 }

/-- **`Pre.poolFixed` is satisfiable with a nonzero exponent, with overlap and a bias**: values iid N(0, N²) (width¹)
    and logits iid N(0, 1) of `⌈N⌉` lanes pooled with overlap, within their certificates, and the run computes
    `(width¹; hi = 4)`. -/
theorem pool_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[poolD, poolD], [gaussRow 0 fun N => N, gaussRow 1 fun _ => 1]⟩
    let cs : List Cert := [gaussRowCert (Mlp2.width 1), gaussRowCert one]
    Pre.poolFixed (fun a => if a = 0 then 4 else 0) wA (fun _ => 1) asm witnessSrc poolWitness gaussianEntries ins
        (fun N => ⌈N⌉₊ * 2) ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧
      ∃ c, poolWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 4 := by
  intro ins cs
  have hpos : ∀ N : ℝ, 1 ≤ N → 0 < poolD N := fun N hN => Nat.mul_pos (wdim_pos hN) (by norm_num)
  refine ⟨⟨rfl, fun a => by dsimp only; split_ifs <;> norm_num, fun a ha => by simp [ha], rfl, rfl, poolD, rfl, rfl,
    fun N _ => by push_cast; linarith, Or.inr ⟨wdim, fun _ => 4, fun _ => 2, fun _ => 1, poolVix, poolOix, poolBias,
      ⟨fun l hl => by simp [poolWitness, FOp.src, drawOf, drawTable] at hl, fun N m _ _ =>
          @measurable_const _ _ _ m _⟩,
      rfl⟩,
    Exp.one, rfl, by simp⟩,
    .cons (gaussRow_conc asm 0 (fun N _ => width_sq N) hpos) (.cons (gaussRow_conc asm 1 (fun N _ => by simp) hpos)
      .nil), ?_⟩
  have hrule : poolWitness.rule.rule [Mlp2.width 1, Exp.one] = some (Mlp2.width 1) := by decide +kernel
  have hf : poolWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Mlp2.width 1, Exp.one] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, poolWitness, convexκ, cs, gaussRowCert]

/-- The depth read witness node: `Ops.depthRead` (the shipped eps 10⁻¹²) at `⌈N⌉` positions of one stack
    entry and one partial sum of one feature, by the query 1; no pseudo-query scale
    (`p = some ⟨none, none, none⟩`: the zero-query branch). -/
noncomputable def depthReadWitness : Node WΩ :=
  { op := ⟨{ kind := "depth_read", stackDepth := some Exp.one, inputSizes := [Mlp2.width 1, Mlp2.width 1] },
      [0, 1], some ⟨none, none, none⟩, {}⟩
    exec := depthReadExec (1 / 1000000000000) wdim (fun _ => 1) (fun _ => 1) (fun _ => 1) wdim wdim wdim
      (fun N => (ix3 ⌈N⌉₊ 1 1).trans (finCongr (by simp)))
          (fun N => (ix3 ⌈N⌉₊ 1 1).trans (finCongr (by simp)))
      (fun _ => Equiv.prodUnique _ _) fun _ _ _ => 1
    κ := convexκ fun a => if a < 2 then 1 else 0 }

/-- **`Pre.depthReadFixed` is satisfiable with a nonzero exponent**: stack and partial iid N(0, N²) (width¹,
    independent), read by the softmax of the query on their keys, within their certificates, and the run computes
    `(width¹; hi = 2)`. -/
theorem depthRead_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[wdim, wdim], [gaussRow 0 fun N => N, gaussRow 1 fun N => N]⟩
    let cs : List Cert := [gaussRowCert (Mlp2.width 1), gaussRowCert (Mlp2.width 1)]
    Pre.depthReadFixed (fun a => if a < 2 then 1 else 0) wA (fun _ => 1) asm witnessSrc depthReadWitness
        gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧
      ∃ c, depthReadWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 2 := by
  intro ins cs
  refine ⟨⟨rfl, fun a => by dsimp only; split_ifs <;> norm_num, rfl, rfl, rfl, rfl, le_rfl,
    fun N _ a ha => by simp only [ins, List.length_cons, List.length_nil] at ha; interval_cases a <;> simp [ins],
    ⟨_, _, _, _, _, _, _, _, _, ⟨fun l hl => by
      simp [depthReadWitness, FOp.src, drawOf, drawTable] at hl, fun N m _ _ => @measurable_const _ _ _ m _⟩, rfl⟩,
    Exp.one, rfl, by simp⟩,
    .cons (gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => wdim_pos hN)
      (.cons (gaussRow_conc asm 1 (fun N _ => width_sq N) fun _ hN => wdim_pos hN) .nil), ?_⟩
  have hrule : depthReadWitness.rule.rule [Mlp2.width 1, Mlp2.width 1] = some (Mlp2.width 1) := by
    decide +kernel
  have hf : depthReadWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Mlp2.width 1, Mlp2.width 1] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, depthReadWitness, convexκ, cs, gaussRowCert, Finset.sum_range_succ]
  norm_num

/-- `⌈N⌉` rows of 2 keys, row-major: entry `k` of row `ρ` at `k + 2ρ`. -/
noncomputable def rowIx (N : ℝ) : Fin ⌈N⌉₊ × Fin 2 ≃ Fin (⌈N⌉₊ * 2) := finProdFinEquiv

/-- The witness rows' layout. -/
noncomputable def rowLayout : RowLayout := ixLayout wdim (fun _ => 2) (fun N => ⌈N⌉₊ * 2) rowIx

/-- The softmax witness node: `⌈N⌉` unmasked rows of 2 keys (keys of scale `N^0`), `cK = CK = 2`. -/
noncomputable def softmaxWitness : Node WΩ :=
  { op := ⟨{ kind := "softmax", keys := some Exp.one }, [0], none, {}⟩
    exec := softmaxExec wdim (fun _ => 2) (fun N => ⌈N⌉₊ * 2) rowIx fun _ _ => none
    κ := softmaxκ 2 2
    law := fun _ => { m4 := some (1 / 2), rows := some rowLayout }
    discharged := ["spread attention"] }

/-- The softmax witness's certificate: exponent 0, two-sided `(1/2, 1/4)`, entry fourth moment 1/2, the rows
    `rowLayout`, no stated assumption (spread attention discharged), a function of the `input` draw. -/
noncomputable def probsCert : Cert :=
  ⟨Exp.one, 1 / 2, some (1 / 4), 1, [], { m4 := some (1 / 2), rows := some rowLayout },
    some ["input"]⟩

/-- **`Pre.softmaxFixed` is satisfiable, two-sided, on a growing batch**: `⌈N⌉` rows of 2 iid N(0, 1) logits within
    their certificate, and the run computes `probsCert` (hi = 1/2, lo = 1/4, the rows' layout). -/
theorem softmax_witness (asm : String → Prop) :
    Pre.softmaxFixed 2 2 wA (fun _ => 1) asm witnessSrc softmaxWitness gaussianEntries
        ⟨[fun N => ⌈N⌉₊ * 2], [gaussRow 1 fun _ => 1]⟩ (fun N => ⌈N⌉₊ * 2) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊ * 2) (gaussRow 1 fun _ => 1)
        (gaussRowCert one) ∧
      softmaxWitness.certify [gaussRowCert one] = some probsCert := by
  refine ⟨⟨rfl, gaussRow 1 fun _ => 1, wdim, fun _ => 2, rowIx, fun _ _ =>
      none, Exp.one, rfl, rfl, rfl, rfl, by simp,
    by norm_num,
    fun N hN => ⟨wdim_pos hN, by norm_num, by norm_num⟩, inferInstance, rfl, rfl, rfl⟩,
    gaussRow_conc asm 1 (fun N _ => by simp) fun _ hN => Nat.mul_pos (wdim_pos hN) (by norm_num), ?_⟩
  have hrule : softmaxWitness.rule.rule [Exp.one] = some Exp.one := by decide +kernel
  have hf : softmaxWitness.fresh [gaussRowCert one] = true := rfl
  rw [Node.certify]
  simp only [hf, ↓reduceIte]
  rw [show [gaussRowCert one].map (·.exp) = [Exp.one] from rfl, hrule]
  norm_num [Cert.of, softmaxWitness, softmaxκ, probsCert, gaussRowCert, Node.stated, statedOf, statedTable,
    Node.deps, FOp.deps, FOp.src, drawOf, drawTable, List.lookup, List.eraseDups_cons, List.eraseDups_nil]

/-- The witness probabilities: the softmax witness's output on the logits `gaussRow 1 1`. -/
noncomputable def attnProbs (N : ℝ) (ω : WΩ) : ℕ → ℝ :=
    softmaxWitness.exec N ω [gaussRow 1 (fun _ => 1) N ω]

/-- The attend witness's layouts: `⌈N⌉` lanes of one query over 2 keys and one value channel, the probabilities in
    the softmax witness's rows, the values row-major. -/
noncomputable def attPix (N : ℝ) : Fin ⌈N⌉₊ × Fin 1 × Fin 2 ≃ Fin (⌈N⌉₊ * 2) :=
  (Equiv.prodCongr (Equiv.refl _) (Equiv.uniqueProd (Fin 2) (Fin 1))).trans (rowIx N)

noncomputable def attVix (N : ℝ) : Fin ⌈N⌉₊ × Fin 2 × Fin 1 ≃ Fin (⌈N⌉₊ * 2) :=
  (Equiv.prodCongr (Equiv.refl _) (Equiv.prodUnique (Fin 2) (Fin 1))).trans finProdFinEquiv

noncomputable def attOix (N : ℝ) : Fin ⌈N⌉₊ × Fin 1 × Fin 1 ≃ Fin ⌈N⌉₊ :=
  (Equiv.prodCongr (Equiv.refl _) (Equiv.prodUnique (Fin 1) (Fin 1))).trans (Equiv.prodUnique _ _)

/-- The attend witness node: `Ops.attendMap` over `⌈N⌉` lanes (`attPix`, `attVix`, `attOix`). -/
noncomputable def attendWitness : Node WΩ :=
  { op := ⟨{ kind := "attend", keys := some Exp.one }, [0, 1], none, {}⟩
    exec := attendExec wdim (fun _ => 1) (fun _ => 2) (fun _ => 1) (fun N => ⌈N⌉₊ * 2)
        (fun N => ⌈N⌉₊ * 2) wdim attPix
      attVix attOix
    κ := convexκ fun a => if a = 1 then 2 else 0
    missingFact := rowsMissing wdim (fun _ => 2) (attendWslot (fun _ => 1) (fun _ => 2) attPix attOix)
    discharged := ["spread attention"] }

/-- **`Pre.attendFixed` is satisfiable with a nonzero exponent** (`CK = 2`): the softmax witness's rows of Gaussian
    logits (`attnProbs`, within the certificate its run computes) over values iid N(0, N²) (width¹, an independent
    row), the rows tied to attend's reads (no fact missing), and the run computes `(width¹; hi = 2)`. -/
theorem attend_witness (asm : String → Prop) :
    let ins : Inputs WΩ := ⟨[fun N => ⌈N⌉₊ * 2, fun N => ⌈N⌉₊ * 2], [attnProbs, gaussRow 0 fun N => N]⟩
    let cs : List Cert := [probsCert, gaussRowCert (Mlp2.width 1)]
    Pre.attendFixed 2 wA (fun _ => 1) asm witnessSrc attendWitness gaussianEntries ins wdim ∧
      List.Forall₂ (fun t c => ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries t.1 t.2 c)
        (ins.dims.zip ins.vals) cs ∧ attendWitness.missingFact cs = none ∧
      ∃ c, attendWitness.certify cs = some c ∧ c.exp = Mlp2.width 1 ∧ c.hi = 2 := by
  intro ins cs
  obtain ⟨hpre, hconc, hcert⟩ := softmax_witness asm
  have hprobs : ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊ * 2) attnProbs probsCert :=
    softmax_kindSound 2 2 wA (fun _ => 1) (fun _ => zero_le_one) asm witnessSrc softmaxWitness gaussianEntries _ _ rfl
      hpre _ _ (.cons hconc .nil) rfl hcert
  have htie : RowsTie wdim (fun _ => 2) (attendWslot (fun _ => 1) (fun _ => 2) attPix attOix) cs :=
    ⟨probsCert, rowLayout, rfl, rfl, fun N _ => ⟨rfl, fun i hi => ⟨i, hi, fun k hk => by
      have hk1 : ¬1 < k := by simp only at hk; omega
      simp [attendWslot, rowLayout, ixLayout, attPix, attOix, show i < ⌈N⌉₊ from hi, show k < 2 from hk,
          hk1]⟩⟩⟩
  refine ⟨⟨rfl, rfl, rfl, rfl, inferInstance, fun l hl => by simp [attendWitness, FOp.src, drawOf, drawTable] at hl,
    _, _, _, _, _, _, _, _, _, rfl, rfl, rfl, rfl, Exp.one, rfl, by simp, fun N hN => ⟨wdim_pos hN, by norm_num⟩⟩,
    .cons hprobs (.cons (gaussRow_conc asm 0 (fun N _ => width_sq N) fun _ hN => Nat.mul_pos (wdim_pos hN)
      (by norm_num)) .nil), by simp [attendWitness, rowsMissing, htie], ?_⟩
  have hrule : attendWitness.rule.rule [Exp.one, Mlp2.width 1] = some (Mlp2.width 1) := by decide +kernel
  have hf : attendWitness.fresh cs = true := rfl
  have hmap : cs.map (·.exp) = [Exp.one, Mlp2.width 1] := rfl
  refine ⟨_, by rw [Node.certify]; simp only [hf, ↓reduceIte]; rw [hmap, hrule]; rfl, rfl, ?_⟩
  simp [Cert.of, attendWitness, convexκ, cs, gaussRowCert, probsCert]

/-- `⌈N⌉` matrices 2 × 2 laid out row-major. -/
noncomputable def sinkIx (N : ℝ) : Fin ⌈N⌉₊ × Fin 2 × Fin 2 ≃ Fin (⌈N⌉₊ * (2 * 2)) :=
  (Equiv.prodCongr (Equiv.refl _) finProdFinEquiv).trans finProdFinEquiv

/-- The sinkhorn witness node: `⌈N⌉` matrices 2 × 2 at the shipped defaults (`iters = 20`, `eps = 10⁻⁶`). -/
noncomputable def sinkhornWitness : Node WΩ :=
  { op := ⟨{ kind := "sinkhorn", rows := some Exp.one }, [0], none, {}⟩
    exec := sinkhornExec 2 20 (1 / 1000000) (fun N => ⌈N⌉₊ * (2 * 2)) wdim sinkIx
    κ := sinkhornκ 2 (1 / 1000000)
    law := fun _ => { m4 := some 1 } }

/-- **`Pre.sinkhornFixed` is satisfiable at the shipped `eps` with the lower constant firing, on a growing batch**:
    `⌈N⌉` matrices of iid N(0, 1) logits within their certificate, and the certificate the run computes is
    two-sided, `(hi, lo) = (1, 1/16)` (exponent `−rows`, of value 0 under the precondition; the rule fails on
    logits of exponent width¹). -/
theorem sinkhorn_witness (asm : String → Prop) :
    Pre.sinkhornFixed 2 20 (1 / 1000000) wA (fun _ => 1) asm witnessSrc sinkhornWitness gaussianEntries
        ⟨[fun N => ⌈N⌉₊ * (2 * 2)], [gaussRow 0 fun _ => 1]⟩ (fun N => ⌈N⌉₊ * (2 * 2)) ∧
      ConcF wA (fun _ => 1) asm witnessSrc gaussianEntries (fun N => ⌈N⌉₊ * (2 * 2)) (gaussRow 0 fun _ => 1)
        (gaussRowCert one) ∧
      ∃ c, sinkhornWitness.certify [gaussRowCert one] = some c ∧ c.hi = 1 ∧ c.lo = some (1 / 16) := by
  refine ⟨⟨_, _, _, Exp.one, rfl, rfl, rfl, rfl, by simp, by norm_num, by norm_num, fun _ hN => wdim_pos hN,
    inferInstance, rfl, rfl, rfl⟩,
    gaussRow_conc asm 0 (fun N _ => by simp) fun _ hN => Nat.mul_pos (wdim_pos hN) (by norm_num), ?_⟩
  obtain ⟨e, he⟩ := Option.isSome_iff_exists.mp
    (show (sinkhornWitness.rule.rule [Exp.one]).isSome = true by decide)
  have hc : sinkhornWitness.certify [gaussRowCert one] = some (Cert.of e (sinkhornWitness.κ [gaussRowCert one])
      (sinkhornWitness.stated ++ []).eraseDups (sinkhornWitness.law [gaussRowCert one])
      (sinkhornWitness.deps [gaussRowCert one])) := by
    rw [Node.certify]
    simp only [show sinkhornWitness.fresh [gaussRowCert one] = true from rfl, ↓reduceIte]
    rw [show [gaussRowCert one].map (·.exp) = [Exp.one] from rfl, he]
    rfl
  refine ⟨_, hc, by simp [Cert.of, sinkhornWitness, sinkhornκ], ?_⟩
  simp [Cert.of, sinkhornWitness, sinkhornκ]
  norm_num

end TensorEngine.AbsInt
