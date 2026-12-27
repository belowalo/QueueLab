"""Generated-only adapter, fixture collision and negative controls."""
from copy import deepcopy
import unittest
import verify as v


def fixture(group="primary",slot=0):
    fit = v.digest(b"fit")
    keys = v.grid(group,slot)
    rows = [[key,key[2]-1,None,None,[(j+1)/15 for j in range(len(v.ARMS[group]))]] for key in keys]
    if group=="primary":
        rows[0][3]="delay_gap"
        rows[0][4][3]=None
    shard={"group":group,"slot":slot,"kind":"forecast","models":deepcopy(v.ARMS[group]),
           "rows":rows,"fit":fit,"prefix_digest":v.digest(b"fixture prefix")}
    proof={"group":group,"slot":slot,"generated_only":True,"production_access":False,
           "forecast":v.hashed(shard),"draft":v.PLAN,"fit":fit,"roster":v.hashed(keys),
           "prefix_digest":shard["prefix_digest"],"book":v.digest(b"book"),"outcome":v.digest(b"label"),"streams":[]}
    for i,arm in enumerate(v.ARMS[group]):
        delay = i==3
        lag = 100_000_000 if delay else 0
        proof["streams"].append({
            "arm":arm,"producer":v.REQUIRED[group][i],"book":proof["book"],"outcome":proof["outcome"],
            "model":v.hashed(0 if delay else i),"prefix":v.hashed(lag),
            "clean_mask":v.hashed([[k,None] for k in keys]),"lag_ns":lag,
            "cutoffs":v.hashed([[k,k[2]-lag-v.STEP,k[2]-lag] for k in keys]),
            "values":v.hashed([[r[0],r[1],r[2],r[3] if delay else None,r[4][i]] for r in rows]),
        })
    return shard,proof


class Offline(unittest.TestCase):
    def test_positive_both_groups(self):
        for group in v.ARMS:
            shard,proof=fixture(group)
            counts=v.verify_joint(shard,proof,v.hashed(proof))
            self.assertEqual(counts[0],1200)
            if group=="primary":
                self.assertEqual(counts[3],1199)

    def test_adversarial_roots_even_when_rehashed(self):
        shard,base=fixture()
        for field,bad in (("book",v.hashed(77)),("outcome",v.hashed(29)),
                          ("prefix",v.hashed(23)),("clean_mask",v.hashed(88)),
                          ("producer","placeholder"),("lag_ns",1),("cutoffs",v.hashed(73)),
                          ("model",base["streams"][0]["model"])):
            proof=deepcopy(base)
            proof["streams"][4][field]=bad
            with self.subTest(field=field), self.assertRaises(ValueError):
                v.verify_joint(shard,proof,v.hashed(proof))

    def test_mixed_existing_fixtures(self):
        release,_=v.release("17A/verified",1)
        book,_,outcome=v.forecast("17A/verified",release,"primary",0)
        meta=v.read(v.RUN/"17C/formal/metrics.json",v.PINS["17C/formal/metrics.json"])
        seq=v.read(v.RUN/"17C/formal/slot_00.json",meta["predictions"]["slot_00.json"])
        self.assertEqual([r[0] for r in book["rows"]],[r[0] for r in seq["rows"]])
        reference,_=v.release("15A/fullgrid",60)
        self.assertNotEqual(outcome,reference["shards"][0]["label"]["sha256"])
        self.assertNotEqual(book["prefix_digest"],seq["prefix_digest"])
        merged=deepcopy(book)
        for a,b in zip(merged["rows"],seq["rows"],strict=True):
            a[4][4:]=b[4][4:]
        self.assertEqual(v.check_rows(merged,"primary",0,release["fit"])[4],1200)
        # Correct physical layout still conceals incompatible fixture roots.
        _, proof=fixture()
        proof.update(fit=book["fit"],forecast=v.hashed(merged),prefix_digest=book["prefix_digest"],
                     book=book["prefix_digest"],outcome=outcome)
        for i,stream in enumerate(proof["streams"]):
            stream["book"]=book["prefix_digest"] if i<4 else seq["prefix_digest"]
            stream["outcome"]=outcome if i<4 else reference["shards"][0]["label"]["sha256"]
            stream["values"]=v.hashed([[r[0],r[1],r[2],r[3] if i==3 else None,r[4][i]]
                                        for r in merged["rows"]])
        with self.assertRaisesRegex(ValueError,"mixed book"):
            v.verify_joint(merged,proof,v.hashed(proof))

    def test_keys_masks_roles(self):
        for mutation in ("side","stock","slot","key","cutoff","missing","bool","arm","delay"):
            shard,proof=fixture()
            first=shard["rows"][0]
            if mutation=="side":
                first[0][3]="bid"
            elif mutation=="stock":
                first[0][0]=v.STOCK["transfer"]
            elif mutation=="slot":
                shard["slot"]=1
            elif mutation=="key":
                shard["rows"][1]=first
            elif mutation=="cutoff":
                first[1]+=1
            elif mutation=="missing":
                shard["rows"].pop()
            elif mutation=="bool":
                first[4][0]=True
            elif mutation=="arm":
                shard["models"].reverse()
            else:
                first[4][3]=0.4
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):
                v.check_rows(shard,"primary",0,proof["fit"])

    def test_untrusted_and_changed_projection(self):
        shard,proof=fixture()
        pin=v.hashed(proof)
        proof["streams"][2]["values"]=v.hashed("changed")
        with self.assertRaisesRegex(ValueError,"external"):
            v.verify_joint(shard,proof,pin)
        with self.assertRaisesRegex(ValueError,"projection"):
            v.verify_joint(shard,proof,v.hashed(proof))

    def test_inventory(self):
        manifest={"generated_only":True,"production_access":False,"draft":v.PLAN,
                  "fit":v.hashed("fit"),"shards":[]}
        with self.assertRaisesRegex(ValueError,"incomplete"):
            v.verify_campaign([],manifest,v.hashed(manifest))

    def test_generated_grid_limits(self):
        self.assertEqual(len(set(v.DATES)),60)
        for group in v.ARMS:
            for slot in range(60):
                keys=v.grid(group,slot)
                self.assertEqual(len(set(map(tuple,keys))),1200)
                self.assertEqual(keys[-1][2]-keys[0][2],599*v.STEP)
                self.assertEqual(keys[0][3],"ask")
                self.assertEqual(keys[-1][3],"bid")
        for slot in (-1,60,False):
            with self.assertRaises(ValueError):
                v.grid("primary",slot)
