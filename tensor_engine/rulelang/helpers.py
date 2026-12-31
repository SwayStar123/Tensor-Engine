"""The shared sum, update and propagation gains (`rules.sum_gains`, `update_gains`, `propagation_gain`) as rule-language
expressions over named arguments (`Ref`; an absent one is empty) and strings (`Param`). Python evaluates these;
`Rules/GenHelpers.lean` is generated from them and `Rules/Gains.lean` proved equal (`Proofs/RuleCheck/Helpers.lean`)."""
from __future__ import annotations

from . import (NOTHING, Absent, And, EffectiveCount, If, MaxOf, Not, Param, Prune, Ref, Scale, StrIn, SumGains, Term,
               Unit, claim, present)

SIZE, FAN_IN, HOW, PART = Ref("size"), Ref("fan_in"), Param("how"), Param("part")


def _sum(effective):
    return Prune(claim("EQUICORRELATED_SUM", size=SIZE, effective=effective))


SUM_GAINS = _sum(EffectiveCount(SIZE, HOW))
EFFECTIVE_SUM_GAINS = _sum(Ref("effective"))        # Python only: a K_eff given as an exponent

_SIGN = claim("SIGN_UPDATE_COHERENCE", fan_in=FAN_IN, positions=Ref("positions"))
# `span`: min(fan_in, fan_out); `exact`: an `ExactRank`'s r, `cap`: a rank cap
_FLAT = If(Absent(Ref("exact")),
           Prune(present("FLAT_UPDATE_ACTION", update=Unit(), fan_in=FAN_IN, rank=Ref("span"), cap=Ref("cap"),
                         x=Unit())),
           present("FLAT_UPDATE_ACTION", update=Unit(), fan_in=FAN_IN, rank=Ref("exact"), x=Unit()))
_UPDATE = If(StrIn(HOW, ("flat",)), _FLAT,
             If(StrIn(HOW, ("aligned",)), Scale("ALIGNED_UPDATE_ACTION", "fan_in", FAN_IN, 0),
                If(StrIn(HOW, ("sign",)), Prune(_SIGN),
                   If(StrIn(HOW, ("independent",)), Scale("INDEPENDENT_UPDATE_ACTION", "fan_in", FAN_IN, 0),
                      SumGains(FAN_IN, HOW)))))
UPDATE_GAINS = If(And(Not(StrIn(PART, ("whole",))), StrIn(HOW, ("sign",))),
                  If(StrIn(PART, ("own",)), Term(_SIGN, 1, 2), Term(_SIGN, 0, 2)),
                  If(StrIn(PART, ("own",)), NOTHING, _UPDATE))

_SPLIT = claim("PROPAGATION_SPLIT", sigma=Unit(), fan_in=FAN_IN, fan_out=Ref("fan_out"), dx=Unit(), factor=Unit(),
               share=Ref("share"))
PROPAGATION_GAIN = If(And(Absent(Ref("share")), Not(StrIn(PART, ("built",)))),
                      Scale("LINEAR_INIT_FORWARD", "fan_in", FAN_IN, 0),
                      If(StrIn(PART, ("whole",)), MaxOf(_SPLIT),
                         If(StrIn(PART, ("built",)), Term(_SPLIT, 0, 2), Term(_SPLIT, 1, 2))))

# Lean name -> (its string parameters, expression), for the generator
LEAN = {"sumGains": (("how",), SUM_GAINS), "updateGains": (("how", "part"), UPDATE_GAINS),
        "propagationGain": (("part",), PROPAGATION_GAIN)}
