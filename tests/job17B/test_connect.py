"""Generated only. The full receipt is required for fitted lineage regression."""
from unittest import TestCase
from unittest.mock import patch
import json
from hashlib import sha256
from pathlib import Path
import connect as c


class Mapping(TestCase):
    def setUp(self):
        self.split = c.gen.gate.Split()
        self.keys = c.gen.roster(self.split,"transfer",0)

    def test_missing_fixed_slot(self):
        keys = c.gen.roster(self.split,"transfer",8)
        rows = c.mapped(keys,8,{name:{} for name in c.tx.ARMS})
        self.assertEqual(len(rows),1200)
        self.assertTrue(all(r[2]=="session_missing" and r[4]==[None,None] for r in rows))
        self.assertTrue(all(y is None for k,y in c.endpoints(8,keys)))

    def test_reversed_side_and_bad_stamp(self):
        keys = self.keys
        with self.assertRaises(ValueError):
            c.mapped(keys[::-1],0,{})
        manifest = c.gen.gate.decode(c.gen.gate.encode(c.mapped(keys,8,{})))
        manifest[0][0][2] += 1
        box = c.gate.box("transfer",0,"forecast",manifest)
        box.update(fit="a"*64,models=c.gen.ARMS["transfer"],prefix_digest="b"*64)
        with self.assertRaisesRegex(ValueError,"key"):
            c.gate.check_forecast(box,"transfer",0,keys,"a"*64)

    def test_foreign_source_blocked(self):
        class Wrong:
            key = (c.replay.split_api.TARGET,"fiction",1,"ask")
        def bad(g, produce):
            list(produce("train"))
        def driver(*args):
            c.tx.train_sources(None,lambda role:[Wrong()])
        with patch.object(c.tx,"train_sources",bad),patch.object(c.replay,"run",driver):
            with self.assertRaisesRegex(ValueError,"foreign training"):
                c.freeze_models()

    def test_study5_pin_and_prior_lineage(self):
        path = c.BASE/"source.json"
        trusted = sha256(path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError,"source pin"):
            c.load_predictions("e"*64)
        evidence, arms = c.load_predictions(trusted)
        prior = json.loads((c.ROOT/"private/runs/16B/receipt.json").read_text(encoding="utf-8-sig"))
        self.assertEqual(evidence["fit"],prior["fit"])
        self.assertEqual(len(arms["pekao"]),70800)
        arms["four"].pop(tuple(self.keys[0]))
        with self.assertRaisesRegex(ValueError,"wrong transfer keys"):
            c.check_mapping(arms,c.replay.split_api.Split(),evidence["fit"])

    def test_sealed_campaign(self):
        root = c.BASE/"trial"
        receipt = json.loads((root/"crosscheck.json").read_bytes())
        report = json.loads((root/"score.json").read_bytes())
        self.assertEqual(receipt["reads"],{"primary":60,"transfer":60})
        self.assertEqual(receipt["release"],report["release"])
        self.assertEqual(len(c.gen.gate.audit(root)),2)
        with self.assertRaises(ValueError):
            c.gate.score(root,receipt["release"])

class BrokenJoin(TestCase):
    def test_corrupt_held_side_after_registration(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        # Only generated primary parameters are needed to exercise the grouped read guard.
        with TemporaryDirectory(dir=c.BASE) as folder:
            lab=Path(folder)/"bad-label"
            identity=c.gate.initialize(lab)
            params=json.loads((c.BASE/"trial/fit.json").read_bytes())
            params["campaign"]=identity
            model_pin=c.gate.save(lab/"fit.json",params)["sha256"]
            original=c.gate.generated_labels

            def swapped(group,slot,keys):
                output=original(group,slot,keys)
                if group=="transfer":
                    output[0],output[1]=output[1],output[0]
                return output
            with patch.object(c.gate,"generated_labels",swapped):
                release=c.gate.register(lab,model_pin,1)
            with self.assertRaisesRegex(ValueError,"label key"):
                c.gate.score(lab,release)
            claims=c.gen.gate.audit(lab)
            self.assertEqual(len(claims),2)
            self.assertTrue(all(not r["receipt"] for r in claims))
            with self.assertRaisesRegex(ValueError,"spent"):
                c.gate.score(lab,release)
