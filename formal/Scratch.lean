import TensorEngine.Proofs.Solver

open TensorEngine.Solver

def u1 : Uniqueness where
  lp := { names := ["x0"], rows := [⟨[(0, 1)], 1⟩], pins := [], point := [1], steps := [⟨0, [(0, 1)]⟩] }
  independent := [⟨0, [(0, 1)]⟩]
  witnesses := []
  rays := []
  face := [⟨[(0, 1)], [(0, 1)]⟩, ⟨[(0, -1)], []⟩]

example : uniqueOk u1 = true := by decide +kernel
example : uniqueOk { u1 with independent := [⟨0, []⟩] } = false := by decide +kernel
example : uniqueOk { u1 with independent := [] } = false := by decide +kernel
example : uniqueOk { u1 with face := [⟨[(0, 1)], []⟩] } = false := by decide +kernel

-- rows: x0 + x1 <= 0, -x0 - x1 <= 0, x0 <= 1; order [x0, x1]; x* = (1, -1)
def u2 : Uniqueness where
  lp := { names := ["x0", "x1"], rows := [⟨[(0, 1), (1, 1)], 0⟩, ⟨[(0, -1), (1, -1)], 0⟩, ⟨[(0, 1)], 1⟩],
          pins := [], point := [1, -1], steps := [⟨0, [(2, 1)]⟩, ⟨1, [(0, 1)]⟩] }
  independent := [⟨0, [(2, 1)]⟩]
  witnesses := [⟨1, [0, 0]⟩]
  rays := [⟨1, [-1, 1]⟩]
  face := [⟨[(1, 1)], []⟩, ⟨[(1, -1)], []⟩]

example : uniqueOk u2 = true := by decide +kernel
example : uniqueOk { u2 with witnesses := [⟨1, [2, -2]⟩] } = false := by decide +kernel
example : uniqueOk { u2 with witnesses := [⟨1, [1, -1]⟩] } = false := by decide +kernel
example : uniqueOk { u2 with rays := [⟨1, [1, -1]⟩] } = false := by decide +kernel
example : uniqueOk { u2 with rays := [⟨1, [1, 1]⟩] } = false := by decide +kernel
example : uniqueOk { u2 with witnesses := [] } = false := by decide +kernel
example : uniqueOk { u2 with independent := [⟨0, [(2, 1)]⟩, ⟨1, [(0, 1)]⟩] } = false := by decide +kernel
example : uniqueOk { u2 with face := [⟨[(1, 1)], [(0, 1)]⟩] } = false := by decide +kernel

#print axioms uniqueness_certificate_identity_holds
