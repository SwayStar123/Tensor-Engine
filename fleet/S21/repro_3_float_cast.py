"""F3: a floating cast (x.to(torch.float16), .type, .type_as) is read as the identity; the graph check runs the module
with the cast neutralised (`frontend._FloatDtype`), so the rounding is unchecked, and nothing states it."""
from common import *
from tensor_engine import format_stated


class Base(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(8, width, bias=False)
        self.head = nn.Linear(width, 2, bias=False)


class Cast(Base):
    def forward(self, x):       # float16 subnormals: 3e-7 keeps ~2 bits
        return self.head((torch.tanh(self.fc1(x)) * 3e-7).to(torch.float16).float() * (1 / 3e-7))


class NoCast(Base):
    def forward(self, x):
        return self.head((torch.tanh(self.fc1(x)) * 3e-7) * (1 / 3e-7))


class Half(Base):
    def forward(self, x):
        return self.head((torch.tanh(self.fc1(x)) * 3e-7).half().float() * (1 / 3e-7))


traced, rules = run(Cast)
plain = run(NoCast)[0]
derivation = derive_for(traced.graph, ADAM)
text = (format_stated(derivation.stated) + format_stated(derivation.conventions)).lower()
model, twin = Cast(4), NoCast(4)
twin.load_state_dict(model.state_dict())
print("got     : traced, graph ops", [op.kind for op in traced.graph.ops], "== cast-free model's:",
      [op.kind for op in traced.graph.ops] == [op.kind for op in plain.graph.ops])
print("          module vs the graph's function, relative difference:",
      round(float((model(X) - twin(X)).norm() / twin(X).norm()), 4))
print("          stated/conventions mention float16 or a cast:", "float16" in text or " cast" in text)
print("expected: a refusal, or a stated assumption naming the cast")
print("same forward spelt .half():", run(Half) if isinstance(run(Half), str) else "traced")
