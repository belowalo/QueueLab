import sys, unittest, uuid, subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"research/15A"))
import shards as s
from generated import gate, BASE

class Tests(unittest.TestCase):
    def setUp(self):
        self.root=s.lab("test-"+uuid.uuid4().hex[:12])
        identity=s.initialize(self.root)
        params=gate.decode(gate.checked_read(BASE/"fullgrid/fit.json"))
        params["campaign"]=identity
        self.pin=s.register(self.root,s.save(self.root/"fit.json",params)["sha256"],1)

    def test_inventory(self):
        left,right=sorted((self.root/"forecasts").glob("*.json"))
        a,b=left.read_bytes(),right.read_bytes()
        left.rename(left.with_suffix(".missing"))
        with self.assertRaises(gate.GateError): s.preflight(self.root,self.pin)
        left.with_suffix(".missing").rename(left)
        for x,y in ((a,a),(b,a)):
            left.write_bytes(x)
            right.write_bytes(y)
            with self.assertRaises(gate.GateError): s.preflight(self.root,self.pin)
        self.assertFalse(gate.audit(self.root))

    def test_replay(self):
        result=s.score(self.root,self.pin)
        self.assertEqual(result["reads"],{"primary":1,"transfer":1})
        with self.assertRaises(gate.GateError): s.score(self.root,self.pin)

    def test_crash(self):
        command="import os,shards as s;s.score(s.lab('%s'),'%s',after_read=lambda:os._exit(73))"%(self.root.name,self.pin)
        proc=subprocess.run([sys.executable,"-B","-c",command],cwd=Path(__file__).resolve().parents[2]/"research/15A")
        self.assertEqual(proc.returncode,73)
        self.assertEqual([x["state"] for x in gate.audit(self.root)],["claimed"]*2)
        with self.assertRaises(gate.GateError): s.score(self.root,self.pin)
