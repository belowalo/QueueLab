from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"research/16C"))
import replay as r
from paired_eval import Key
from scenarios import rows


class StrictReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with r.threadpool_limits(limits=1):
            join, cls.streams, arms, members, cls.stats, _ = r.generate()
            cls.labels = join.load()
            cls.snapshot = tuple(cls.labels)
            cls.reader = Mock(return_value=cls.labels)
            join.load = cls.reader
            cls.report = join.run(cls.streams,arms,members)["study3"]
            cls.book = r.tape(92,12)
            cls.key = Key("FICTION",r.DAY.isoformat(),r.T,"bid")

    def test_strict_ties_and_flow(self):
        case = r.GRID["delay_100ms"]
        c, old = r.cutoffs(r.T,case)
        self.assertEqual((c,old),(r.T-100*r.MS,r.T-r.STEP-100*r.MS))
        for boundary in (c,old):
            self.assertEqual(self.book.before(boundary)["last_event_ns"],boundary-200*r.MS)
            self.assertEqual(self.book.before(boundary+1)["last_event_ns"],boundary)
        token = r.inputs(self.book,self.key,r.T,case)[0]
        size = lambda book: sum(q for q,_ in book["bids"][10000])
        self.assertEqual(token.count[r.COUNT_FIELDS.index("bid_1_net_flow")],
                         size(self.book.before(c))-size(self.book.before(old)))

    def test_batch_boundary_and_grid_aliases(self):
        for width in (10,100,500,1000):
            case = r.GRID[f"batch_{width}ms_phase_0"]
            self.assertEqual(case.cutoff(r.T,r.MIDNIGHT), r.T-width*r.MS)
            self.assertEqual(case.cutoff(r.T+1,r.MIDNIGHT),r.T)
            self.assertEqual(r.cutoffs(r.T,r.GRID[f"batch_{width}ms_phase_{width//2}"])[0],
                             r.T-width*r.MS//2)
            fixed = self.streams[f"delay_{width}ms"]
            self.assertEqual([(x.key,x.probability,x.unavailable_reason) for x in fixed],
                             [(x.key,x.probability,x.unavailable_reason) for x in self.streams[f"batch_{width}ms_phase_0"]])

    def test_actual_11b_prefix_generator(self):
        for case in r.GRID.values():
            def source(day,cutoffs):
                return (self.book.before(c) for c in cutoffs)
            for meta, values in rows(r.DAY.isoformat(),[r.T,r.T+r.STEP],case,source):
                key = self.key._replace(t_ns=meta["t_ns"],side=meta["side"])
                feature = r.inputs(self.book,key,key.t_ns,case)[0]
                self.assertEqual(feature.count[1:],tuple(values[col] for col in r.COUNT_FIELDS[1:]))

    def test_missing_reset_and_future_mutation(self):
        events = r.bridge.generated()
        missing = r.Replay([])
        self.assertEqual(r.inputs(missing,self.key,r.T,r.GRID["delay_0ms"])[1],"missing_prefix")
        cut = r.T-100*r.MS
        original = r.inputs(self.book,self.key,r.T,r.GRID["delay_100ms"])
        changed = r.Replay(tuple(e for e in events if e.ns < r.T))
        self.assertNotEqual(changed.before(r.T)["epoch"],None)
        events = [e for e in events if e.ns < cut]
        reset = r.Replay(events+[replace(e,ns=cut-1) for e in r.bridge.generated()[:11]])
        self.assertEqual(r.inputs(reset,self.key,r.T,r.GRID["delay_100ms"])[1],"invalid_or_reset")
        late = r.Message(cut,b"M",1,1,10000,99,99,1)
        mutated = r.Replay(events+[late])
        self.assertEqual(r.inputs(mutated,self.key,r.T,r.GRID["delay_100ms"]),
                         r.inputs(r.Replay(events),self.key,r.T,r.GRID["delay_100ms"]))
        self.assertIsNotNone(original[0])

    def test_labels_keys_and_signed_scoring(self):
        self.reader.assert_called_once_with()
        self.assertEqual(self.labels,self.snapshot)
        labels = {row.key:row.depth_loss for row in self.labels}
        clean = {row.key:row.probability for row in self.streams[r.COUNT]}
        self.assertEqual(len(clean),1440)
        self.assertEqual(self.report["delay_0ms"]["equal_date_brier_gain"],0.)
        for view in r.VIEWS:
            degraded = {row.key:row for row in self.streams[view]}
            self.assertEqual(labels.keys(),degraded.keys())
            by_day = r.defaultdict(list)
            for key, row in degraded.items():
                if row.probability is None:
                    self.assertEqual(row.unavailable_reason,"off_phase")
                    continue
                y = labels[key]
                by_day[key.session].append((row.probability-y)**2-(clean[key]-y)**2)
            self.assertEqual(len(by_day),60)
            self.assertAlmostEqual(r.fsum(sum(v)/len(v) for v in by_day.values())/60,
                                   self.report[view]["equal_date_brier_gain"])
        self.assertEqual(self.stats["delay_100ms"]["excluded_off_phase"],2)
        self.assertEqual(self.stats["delay_0ms"]["available"],1440)
        self.assertEqual(self.stats["delay_100ms"]["available"],1438)
        self.assertEqual(self.report["common"]["delay_0ms"]["equal_date_brier_gain"],0)
