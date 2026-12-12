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

/-- Depth-first search on a signed spanning set. Each cone query spends one unit
    of the shared budget, including failed branches and their siblings. -/
def searchRemaining (c : Cone) : Nat → List (Scale × Scale) → Except String Bool
  | _, [] => .ok false
  | 0, _ :: _ => .error "joint domain work limit exhausted"
  | n + 1, (d, e) :: ps =>
    match intersect d c with
    | .error msg => .error msg
    | .ok none => searchRemaining c n ps
    | .ok (some _) => match e with
      | [] => .ok true
      | g :: rest => searchRemaining c n (branches d g rest ++ ps)

def remaining (c : Cone) (d e : Scale) (budget : Nat) : Except String Bool :=
  searchRemaining c budget [(d, e)]

end TensorEngine.Core.Exclusion
