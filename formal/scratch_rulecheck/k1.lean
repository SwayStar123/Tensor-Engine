import TensorEngine.Rules.Sweep
open TensorEngine.Rules
theorem t1 : Exp.add [("width", 1)] [("depth", 1/2), ("width", 1/2)] = [("depth", 1/2), ("width", 3/2)] := by decide +kernel
theorem t2 : Exp.add [("width", 1)] [("depth", 1/2), ("width", 1/2)] = [("depth", 1/2), ("width", 3/2)] := rfl
#print axioms t1
#print axioms t2
