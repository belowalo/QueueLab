"""Offline, synthetic shard and model-order verification for 17C."""
import json
from math import fsum
from train import ROOT, g, a, shards, p, OUTPUT


def verify():
    path = OUTPUT/"formal"
    metrics = json.loads((path/"metrics.json").read_text(encoding="utf8"))
    other = json.loads((OUTPUT/"repeat/metrics.json").read_text(encoding="utf8"))
    for field in ("model_pin","predictions","known","full_slots","full_interval","projected_receipt"):
        assert metrics[field]==other[field]
    assert p.digest(path/"lineage.json")==metrics["model_pin"]
    lineage=json.loads((path/"lineage.json").read_text(encoding="utf8"))
    assert all(p.digest(ROOT/"research"/file)==sha for file,sha in lineage["code"].items())
    split = g.gate.Split()
    usable = []
    for slot in range(60):
        keys = g.roster(split,"primary",slot)
        name = f"slot_{slot:02d}.json"
        assert p.digest(path/name)==p.digest(OUTPUT/"repeat"/name)==metrics["predictions"][name]
        payload = json.loads((path/name).read_bytes())
        rows = shards.check_forecast(payload,"primary",slot,keys,metrics["model_pin"])
        target = g.generated_labels("primary",slot,keys)
        with_truth = [(r[4],y) for r,(k,y) in zip(rows,target,strict=True) if y is not None]
        assert len(with_truth)==metrics["known"][slot]
        if len(with_truth)<g.LIMIT:
            assert metrics["full_slots"][slot] is None
            continue
        keyed = {seed:({i:(v[j]-y)**2 for i,(v,y) in enumerate(with_truth)},
                       {i:(v[j+1]-y)**2 for i,(v,y) in enumerate(with_truth)})
                 for j,seed in zip((4,6,8),a.SEEDS,strict=True)}
        gain = g.protocol.paired_seed_delta(keyed)
        assert gain == metrics["full_slots"][slot]
        usable.append(gain)
    assert len(usable)>=54
    print("Full usable slots, rows, gain",len(usable),sum(metrics["known"]),fsum(usable)/len(usable))
    print("Reduced slots",sum(x is not None for x in metrics["projected_receipt"]["gain_by_slot"]))
    for seed, cost in metrics["costs"].items():
        print(seed,cost["labeled_windows"],cost["labeled_positives"],cost["distinct_windows_drawn"],
              [(k,round(v["wall_seconds"],4)) for k,v in cost["stages"].items()])
    print(metrics["full_interval"])


if __name__=="__main__":
    verify()
