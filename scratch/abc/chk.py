from common import *
print("own.factors", own.factors, type(list(own.factors)[0]))
print("two.factors", two.factors)
print("rule keys", list(two_rules))
for nm,rules in (("A",two_rules),("B",B_rules)):
    print("== ",nm, "factors", {k:str(v.at(RATES)) for k,v in (two if nm=="A" else Bd).factors.items()})
    for k,r in rules.items():
        ev=lambda m: None if m is None else m.at(RATES)
        print(" ",k,"init",ev(r.init_std),"lr",ev(r.lr),"mult",ev(r.multiplier))
