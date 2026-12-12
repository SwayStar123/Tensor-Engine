/- A rule's excluded rays: a finite union of cones, each given by strict homogeneous
   inequalities. Pull back along the generators of the queried closed cone; now the
   alternative is exactly Scale's positive ray / Gordan certificate. -/
import TensorEngine.Core.Scale

namespace TensorEngine.Core.Exclusion

open TensorEngine.Rules

/-- One positive conjunction suffices. For log-build directions only the signs of
    the linear forms need cross the boundary (certified.sign_of_log). -/
def hits (values : List (List Rat)) : Bool :=
  values.any fun g => g.all (0 < ·)

def dot (w : Ray) (m : Exp) : Rat := Scale.dotOn (Exp.sortAxes m.axes) w m

def point (s : Scale) (w : Ray) : Bool := hits (s.map (·.map (dot w)))

/-- Named generators: a coordinate face uses its axes as names and unit vectors as rays. -/
abbrev Cone := List (String × Ray)

def keys (c : Cone) := c.map Prod.fst

def gen (c : Cone) (i : String) : Ray := (c.lookup i).getD []

def pull (c : Cone) (m : Exp) : Exp := Exp.build (keys c) fun i => dot (gen c i) m

/-- A witness in generator coordinates, or none only after refuting every group. -/
def intersect (s : Scale) (c : Cone) : Except String (Option Ray) :=
  match Scale.firstSome (fun g => Scale.search [] [] (g.map (pull c))) s with
  | .ok (some w) =>
    if w.all (0 ≤ ·.2) && hits (s.map (·.map fun m => Scale.dotOn (Exp.sortAxes (keys c)) w (pull c m)))
    then .ok (some w) else .error "excluded ray failed its check"
  | other => other

/-- A certified atlas covers only its closed nonnegative coordinate face. -/
def covers (w : Ray) (face : List String) : Bool :=
  w.axes.all fun a => w.get a == 0 || (decide (0 < w.get a) && face.contains a)

/-- Mixing two axes of a split component requires a scoped reading. For a skipped
    diagonal (a component of two), only an atlas covering the ray can supply it. -/
def mixed (w : Ray) (components atlases : List (List String)) : Bool :=
  !(atlases.any (covers w)) && components.any fun axes =>
    axes.any fun a => w.get a != 0 && axes.any fun b => a != b && w.get b != 0

end TensorEngine.Core.Exclusion
