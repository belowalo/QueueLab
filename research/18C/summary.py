"""Summarize the fixed diagnostic matrix without altering the historical gate."""
from probe import OUT,verify,old,json


def summarize():
    verify()
    result = {}
    for case in ("default","Haswell","Sandybridge","Nehalem","Prescott"):
        path=OUT/(case+".json")
        payload=json.loads(path.read_text(encoding="utf8"))
        rows=payload["results"]
        if case=="default":
            base=rows
        require_pools=[p[1] for p in payload["pools"] if p[0]=="openblas"]
        assert len(require_pools)==2 and all(p[2]==1 for p in payload["pools"])
        if case!="default":
            assert require_pools==[{"Prescott":"Katmai"}.get(case,case)]*2
        native={k:r for k,r in rows.items() if k.endswith("_native")}
        assert len(native)==6
        assert all(v["training_sha"]==base[k]["training_sha"] for k,v in native.items())
        result[case]=dict(sha=old.digest(path),kernels=require_pools,
            changed_weights=sum(v["coefficients"]!=base[k]["coefficients"] for k,v in native.items()),
            layout_changes=sum(v["prediction_sha"]!=rows[k.rsplit("_",1)[0]+"_native"]["prediction_sha"]
                               for k,v in rows.items()),
            score_gap=max(v["scoring_delta"] for v in rows.values()),
            archive_max=max(v["archive"]["max_delta"] for v in native.values()),
            archive_failures=sum(v["archive"]["failures"] for v in native.values()),
            saved_max=max(v["saved"]["max_delta"] for v in native.values()),
            max_brier=max(v["archive"]["brier_delta"] for v in native.values()))
        print(case,result[case])
    assert result["default"]["saved_max"]==0 and result["default"]["archive_failures"]==2215
    assert all(v["archive_failures"]>0 for v in result.values())
    with (OUT/"summary.json").open("x",encoding="utf8") as stream:
        json.dump(result,stream,indent=2)


if __name__=="__main__":
    summarize()
