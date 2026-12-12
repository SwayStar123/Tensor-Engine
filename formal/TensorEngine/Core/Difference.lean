/- Nonemptiness of one open domain minus another. Missing a conjunction requires
   one row ≤ 0. Keep the equality stratum: an open exclusion can leave only a wall. -/
import TensorEngine.Core.Exclusion

namespace TensorEngine.Core.Exclusion

open TensorEngine.Rules

def pivot (m : Exp) : String := (m.axes.find? (fun a => m.get a != 0)).getD ""

/-- Substitute for the pivot coordinate on the hyperplane m = 0. A zero row acts as identity. -/
def project (m t : Exp) : Exp :=
  Exp.sub t (Exp.smul (t.get (pivot m) / m.get (pivot m)) m)

def sectionAt (m : Exp) (s : Scale) : Scale := s.map (·.map (project m))

def branches (d : Scale) (g : List Exp) (rest : Scale) : List (Scale × Scale) :=
  g.flatMap fun m =>
    [(d.map (Exp.neg m :: ·), rest), (sectionAt m d, sectionAt m rest)]

def anyBranch (f : Scale × Scale → Except String Bool) : List (Scale × Scale) → Except String Bool
  | [] => .ok false
  | x :: xs => match f x with
    | .ok false => anyBranch f xs
    | b => b

/-- Query on a signed spanning set. Each branch is again the original cone query,
    with one fewer group to avoid. Stop as soon as the required rows are infeasible. -/
def remaining (c : Cone) (d e : Scale) (depth : Nat) : Except String Bool :=
  match intersect d c with
  | .error msg => .error msg
  | .ok none => .ok false
  | .ok (some _) => match e with
    | [] => .ok true
    | g :: rest => match depth with
      | 0 => .error "exclusion depth exhausted"
      | n + 1 => anyBranch (fun p => remaining c p.1 p.2 n) (branches d g rest)

end TensorEngine.Core.Exclusion
