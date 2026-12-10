/- P450's C2 certificate (character support, T2 §4(d)): a sum ⟨a, b⟩ over a program whose centred symmetric init
   tensors (generators) are flipped in sign has no flip-invariant component when the Fourier supports of a and b, over
   the flip group GF(2)^P, are disjoint. A character is a bit set of generators (a `Nat`).

   Each instruction's value is kept as a polynomial with rational coefficients in earlier values (entrywise ring ops
   are expanded and identical monomials cancel exactly: P450's constant folding); any other op opens a new atom whose
   support is computed from its inputs': a generator `{e_p}`, a constant `{0}`, a bilinear op the sumset, a map the
   span of its inputs' characters, an odd (even) map only the span's characters a given flip `s` negates (keeps),
   where `s` must negate every input character. Soundness: `Proofs/Core/Support.lean`. Lean core only. -/

namespace TensorEngine.Core.Support

inductive Instr
  | gen (p : Nat)                     -- a centred symmetric init tensor, generator `p`
  | const                             -- anything the flips leave fixed: an input, a constant, a non-symmetric init
  | num (q : Rat)                     -- `q` times the ring's one
  | lin (terms : List (Rat × Nat))    -- Σ q · value
  | mul (i j : Nat)                   -- entrywise product
  | bil (i j : Nat)                   -- any bilinear op
  | odd (s : Nat) (args : List Nat)   -- odd under negating all args at once; `s` a flip negating every input
  | even (s : Nat) (args : List Nat)  -- an even map, likewise
  | map (args : List Nat)             -- any map
  | wrap (i : Nat)                    -- the value itself, as a new atom (caps the polynomial's size)

/-- A monomial (sorted atom indices) and its coefficient. -/
abbrev Poly := List (List Nat × Rat)

/-- The size past which a support or a polynomial is refused (the sum stays undetermined). -/
def cap : Nat := 4096

def insertSorted (x : Nat) : List Nat → List Nat
  | [] => [x]
  | y :: ys => if x ≤ y then x :: y :: ys else y :: insertSorted x ys

def monoMul (m m' : List Nat) : List Nat := m.foldr insertSorted m'

/-- Adds a term, merging it into an equal monomial's coefficient. -/
def addTerm : Poly → List Nat × Rat → Poly
  | [], t => [t]
  | (m, c) :: p, (m', c') => if m == m' then (m, c + c') :: p else (m, c) :: addTerm p (m', c')

def normalize (p : Poly) : Poly := (p.foldl addTerm []).filter (·.2 != 0)

def polyMul (p p' : Poly) : Poly :=
  normalize (p.flatMap fun (m, c) => p'.map fun (m', c') => (monoMul m m', c * c'))

def sumset (A B : List Nat) : List Nat := (A.flatMap fun x => B.map (x ^^^ ·)).eraseDups

/-- The characters the products of signs of `U`'s characters carry: their span (it stops growing past `cap`). -/
def span : List Nat → List Nat
  | [] => [0]
  | u :: us =>
    let s := span us
    if s.contains u || cap < s.length then s else s ++ s.map (· ^^^ u)

/-- The number of set bits of `n` (all below `log2 n + 1`) is odd. -/
def par (n : Nat) : Bool := ((List.range (n.log2 + 1)).filter n.testBit).length % 2 == 1

/-- Per instruction: its value as a polynomial in earlier values (an atom: itself), and its support. -/
abbrev State := List (Poly × List Nat)

def supportAt (st : State) (j : Nat) : List Nat := (st.getD j ([], [])).2

def monoSupport (st : State) (m : List Nat) : List Nat := m.foldr (fun j acc => sumset (supportAt st j) acc) [0]

def polySupport (st : State) (p : Poly) : List Nat := (p.flatMap fun (m, _) => monoSupport st m).eraseDups

/-- A polynomial's size plus the sizes its monomials' supports reach before deduplication. -/
def polyWork (st : State) (p : Poly) : Nat :=
  p.length + (p.map fun (m, _) => (m.map fun j => max 1 (supportAt st j).length).prod).sum

def arg (st : State) (i : Nat) : Except String Poly :=
  if h : i < st.length then pure st[i].1 else throw s!"instruction {st.length} reads {i}, not an earlier one"

def bounded (what : String) (xs : List α) : Except String (List α) :=
  if xs.length ≤ cap then pure xs else throw s!"a {what} past {cap}: undetermined"

/-- An atom at the next index with support `T`. -/
def atom (st : State) (T : List Nat) : Except String State := do
  pure (st ++ [([([st.length], 1)], ← bounded "support" T)])

/-- A value given by polynomial `p`. -/
def poly (st : State) (p : Poly) : Except String State := do
  let p ← bounded "polynomial" p
  pure (st ++ [(p, ← bounded "support" (polySupport st p))])

def inputs (st : State) (args : List Nat) : Except String (List Nat) := do
  let polys ← args.mapM (arg st)
  bounded "span" (span (← bounded "input support" (polys.flatMap (polySupport st))).eraseDups)

def negated (st : State) (s : Nat) (args : List Nat) : Except String (List Nat) := do
  let polys ← args.mapM (arg st)
  match (polys.flatMap (polySupport st)).find? fun χ => !par (χ &&& s) with
  | some χ => throw s!"flip {s} keeps input character {χ}"
  | none => inputs st args

def exec (st : State) : Instr → Except String State
  | .gen p => atom st [1 <<< p]
  | .const => atom st [0]
  | .num q => poly st (normalize [([], q)])
  | .lin terms => do
    let parts ← terms.mapM fun (q, i) => do pure ((← arg st i).map fun (m, c) => (m, q * c))
    poly st (normalize parts.flatten)
  | .mul i j => do poly st (polyMul (← arg st i) (← arg st j))
  | .bil i j => do atom st (sumset (polySupport st (← arg st i)) (polySupport st (← arg st j)))
  | .odd s args => do atom st ((← negated st s args).filter fun χ => par (χ &&& s))
  | .even s args => do atom st ((← negated st s args).filter fun χ => !par (χ &&& s))
  | .map args => do atom st (← inputs st args)
  | .wrap i => do atom st (polySupport st (← arg st i))

/-- A bound on the lists an instruction's `exec` builds (spans stop at `cap` themselves). -/
def work (st : State) : Instr → Nat
  | .gen p => p
  | .const | .num _ => 0
  | .lin terms => (terms.map fun t => polyWork st (st.getD t.2 ([], [])).1).sum
  | .mul i j | .bil i j => polyWork st (st.getD i ([], [])).1 * polyWork st (st.getD j ([], [])).1
  | .odd _ args | .even _ args | .map args => (args.map fun i => polyWork st (st.getD i ([], [])).1).sum
  | .wrap i => polyWork st (st.getD i ([], [])).1

def step (st : State) (ins : Instr) : Except String State :=
  if cap < work st ins then throw s!"instruction {st.length} past {cap}: undetermined" else exec st ins

def run (prog : List Instr) : Except String State := prog.foldlM step []

/-- Whether C2 certifies ⟨value a, value b⟩: their supports are disjoint. -/
def check (prog : List Instr) (a b : Nat) : Except String Bool := do
  let st ← run prog
  if st.length ≤ max a b then throw s!"the sum reads {max a b}, past the program's {st.length} values"
  let pa ← arg st a
  let pb ← arg st b
  pure (!(polySupport st pa).any (polySupport st pb).contains)

end TensorEngine.Core.Support
