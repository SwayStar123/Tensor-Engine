/- Prepare the backward rule's shared context once. Only parse success is
   consumed: exercise the protocol's own decoder independently at each
   fallible field, retaining failures unless an earlier value overrides them. -/
import TensorEngine.Core.Netsor

namespace TensorEngine.Core.Netsor
namespace TieContext
open TensorEngine.Rules Protocol

private theorem ok_bind {α β : Type} [Inhabited α] (x : Except String α) (f : α → Except String β) :
    (x >>= f).isOk = (x.isOk && (f (x.toOption.getD default)).isOk) := by
  cases x <;> rfl

private theorem ok_pure {α : Type} (x : α) : (pure x : Except String α).isOk = true := rfl

local instance : Inhabited Assumptions := ⟨{}⟩

def fields : List String := ["deviations","st","ur","ic","ao","bm","pr","prd","factor","exact","moment"]

def single (k : String) (s : Option String) : Fields := s.toList.map (k, ·)

private theorem lookup_single (k l : String) (v : Option String) :
    lookupField (single k v) l = if k == l then v else none := by
  cases v <;> by_cases h : k = l <;> simp [single, lookupField, h]

private theorem ok_ite {α : Type} (p : Prop) [Decidable p] (x y : Except String α) :
    (if p then x else y).isOk = if p then x.isOk else y.isOk := by
  split <;> rfl

private theorem factor_check (p : Prop) [Decidable p] (a b : Bool) :
    (if p then a else b && a) = ((if p then true else b) && a) := by
  split <;> simp

private def items {α : Type} (parse : String → Except String α) (s : String) : Bool :=
  if s == "-" then true else ((s.splitOn "|").mapM parse).isOk

private def initCheck (s : String) :=
  if s == "_" then true else if s == "-" then true else (some <$> (s.splitOn "|").mapM parseCoherent).isOk

private def defaultCheck : Option String → Bool
  | none => true
  | some s => (parseOpt s).isOk

set_option maxHeartbeats 1200000 in
private theorem assumptions_ok (f : Fields) : (assumptions f).isOk =
    (items parseStructure (str f "st" "-") && (items parseRank (str f "ur" "-") &&
      (initCheck (str f "ic" "_") && (items (parseNamed "across overlap") (str f "ao" "-") &&
        (items parseBroadcastMean (str f "bm" "-") &&
        (items parseShare (str f "pr" "-") && defaultCheck (lookupField f "prd"))))))) := by
  unfold assumptions
  cases h : lookupField f "prd" <;>
    simp only [ok_ite, ok_bind, ok_pure, Bool.true_and, Bool.and_true, factor_check, items, initCheck, defaultCheck]

private def deviations : Option String → Bool
  | none | some "-" => true
  | some s => ((s.splitOn ";").mapM parseDeviation).isOk

private def moment (s : Option String) : Bool := (pctDecode (s.getD "unread")).isOk

private theorem unread_ok : (pctDecode "unread").isOk = true := by decide +kernel

private theorem context_ok (f : Fields) : (context f).isOk =
    (deviations (lookupField f "deviations") &&
      ((assumptions f).isOk && ((opt f "factor").isOk && ((opt f "exact").isOk &&
        moment (lookupField f "moment"))))) := by
  unfold context
  split <;> simp only [ok_bind, ok_pure, Bool.true_and, Bool.and_true, deviations, moment, str]
  all_goals first | rfl | (split <;> simp_all)

def check (k : String) (s : Option String) := (context (single k s)).isOk

set_option maxHeartbeats 600000 in
theorem check_fields (f : Fields) : (context f).isOk =
    fields.all (fun k => check k (lookupField f k)) := by
  simp only [fields, List.all_cons, List.all_nil, check, context_ok, assumptions_ok,
    str, opt, lookup_single, Bool.and_true]
  simp +decide [ok_pure, items, defaultCheck, initCheck, deviations, moment, unread_ok, Bool.and_assoc]

/-- Cache both successful and failed parses. Absence, unlike failure,
    permits a later field to supply the value. -/
def prepare (f : Fields) : List (String × Option Bool) :=
  fields.map fun k => (k, (lookupField f k).map fun v => check k (some v))

private theorem check_none (k : String) : check k none = true := by
  simp only [check, single, Option.toList, List.map]
  decide +kernel

def valid (defaults : List (String × Option Bool)) (early late : Fields) : Bool :=
  defaults.all fun (k, stored) =>
    match lookupField early k with
    | some v => check k (some v)
    | none => match stored with
      | some ok => ok
      | none => (lookupField late k).all (fun v => check k (some v))

private theorem lookup_append (f g : Fields) (k : String) :
    lookupField (f ++ g) k = (lookupField f k).or (lookupField g k) := by
  simp only [lookupField, List.find?_append]
  cases f.find? _ <;> rfl

theorem valid_eq (base early late : Fields) :
    valid (prepare base) early late = (context (early ++ base ++ late)).isOk := by
  rw [check_fields, valid, prepare, List.all_map]
  congr 1
  funext k
  simp only [Function.comp_def, lookup_append]
  cases lookupField early k <;> cases lookupField base k <;> cases lookupField late k <;>
    first | rfl | exact check_none k |>.symm


/-- Omit malformed entries, preserving the order of the rest. -/
def entry (s : String) : Option (String × String) :=
  match s.splitOn ">" with
  | [n, v] => some (n, v)
  | _ => none

def first (xs : List String) (name : String) : Option String :=
  xs.findSome? fun e => match e.splitOn ">" with
    | [n, v] => if n == name then some v else none
    | _ => none

def alignments (xs : List String) : Prepared (String → Option String) :=
  let kv := xs.filterMap entry
  let n := kv.length
  let index := buckets Prod.fst n kv
  ⟨fun name => lookupField (index[bucket n name]?.getD []) name⟩

theorem alignments_eq (xs : List String) : (alignments xs).read = first xs := by
  funext name
  have hf : lookupField (xs.filterMap entry) name = first xs name := by
    induction xs with
    | nil => rfl
    | cons x xs ih =>
      unfold lookupField first at *
      simp only [List.filterMap_cons, List.findSome?_cons, entry]
      rcases he : x.splitOn ">" with _ | ⟨n, _ | ⟨v, _ | rest⟩⟩
      · exact ih
      · exact ih
      · by_cases h : n = name
        · simp [h]
        · simpa [h] using ih
      · exact ih
  rw [← hf]
  simp only [alignments, lookupField, buckets_get, Option.getD_some, List.find?_filter]
  congr 2
  funext x
  by_cases h : x.1 = name <;> simp [h]

end TieContext
end TensorEngine.Core.Netsor
