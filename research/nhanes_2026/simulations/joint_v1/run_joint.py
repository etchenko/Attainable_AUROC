"""Paired extension of frozen v1 datasets; never writes to the original study."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
OLD = HERE.parent
sys.path.insert(0, str(OLD))
import run_study as study
import joint

OUT = HERE/"outputs"
SEED = 2026101602
SIGMAS = [0., .5, 1.5]
KEYS = ["A", "C", "D", "E"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    def convert(x):
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
        raise TypeError(type(x).__name__)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=convert)+"\n")


def old_config():
    return json.loads((OLD/"MAIN_CONFIG_v1.json").read_text())


def old_records():
    return [json.loads(line) for line in (study.OUT/"estimator_replications.jsonl").read_text().splitlines()]


def source_files():
    return [OLD/"MAIN_CONFIG_v1.json", OLD/"run_study.py", OLD/"validate_marker_truth.py",
            OLD.parent/"methods/grouped_clayton.py", OLD.parent/"methods/grouped_clayton.R",
            *sorted(study.OUT.glob("*"))]


def source_manifest():
    root = OLD.parents[2]
    return {str(p.relative_to(root)): sha(p) for p in source_files() if p.is_file()}


def verify_manifest(manifest):
    root = OLD.parents[2]
    assert all(sha(root/p) == v for p, v in manifest.items()), "Historical source/output changed"


def truth_phase():
    if (OUT/"truth.json").exists():
        raise RuntimeError("Truth already saved; use a new version for changes")
    oldtruth = json.loads((study.OUT/"truth.json").read_text())
    markers = json.loads((study.OUT/"marker_truth_validation.json").read_text())
    lookup = {r["law"]["name"]: r["primary"] for r in oldtruth["laws"]}
    ml = {(r["law"], r["score"]): r for r in markers["rows"]}
    rows = []
    for s in old_config()["estimator_scenarios"]:
        name = s["law"]["name"]
        primary = lookup[name]
        optimal_order = name != "clayton_nonoptimal"
        c = primary["B"] if optimal_order else primary["C0"]
        if optimal_order:
            assert abs(primary["B"]-primary["C0"]) < 5e-7
        for sigma in SIGMAS:
            a = primary["B"] if sigma == 0 else ml[name, f"primary_noisy_{sigma:.1f}"]["truth"]
            assert a <= c+5e-7
            rows.append(dict(scenario=s["name"], sigma=sigma, A=a, C=c, D=c-a, E=a/c,
                             B=primary["B"], law=name, ordering_optimal=optimal_order,
                             marker_refinement=0. if sigma == 0 else ml[name,f"primary_noisy_{sigma:.1f}"]["numerical_refinement"],
                             posterior_C0=primary["C0"]))
    write(OUT/"truth.json", dict(created_utc=datetime.now(timezone.utc).isoformat(), rows=rows,
          convention="C=B by established ordering for all laws except clayton_nonoptimal; no clipping of estimates",
          preserved_sources=source_manifest()))
    print("Saved",len(rows),"independent numerical target rows and historical source hashes",flush=True)


def replay(s, legacy):
    rng = np.random.default_rng(np.random.SeedSequence(legacy["seed_entropy"]))
    t1, t2 = study.draw_times(rng, s["n"], s["law"])
    t, c, fraction = study.observed_sample(rng,t1,t2,s["law"],s["censor"])
    assert abs(fraction-legacy["censor_fraction"]) < 1e-14
    entropy = [SEED, 700, s["index"], legacy["replication"]]
    eps = np.random.default_rng(np.random.SeedSequence(entropy)).normal(size=s["n"])
    marker = -np.log(t1)[:,None]+eps[:,None]*np.asarray(SIGMAS)[None,:]
    return rng, t, c, marker, entropy


def one(s, legacy, refit_boot=False):
    start = time.perf_counter()
    rng,t,c,m,entropy = replay(s,legacy)
    h=s["law"]["horizon"]
    record=dict(scenario=s["name"],replication=legacy["replication"],n=s["n"],
                event_seed=legacy["seed_entropy"],marker_seed=entropy,fit_theta=s["fit_theta"],
                censor_fraction=legacy["censor_fraction"],status="failure",
                bootstrap_requested=legacy["bootstrap_requested"],bootstrap=[],bootstrap_failures=0)
    try:
        point=joint.estimate(t,c,m,h,s["fit_theta"])
        delta=max(abs(point["C"]-legacy["oracle_auc"]),abs(point["B"]-legacy["ranking_auc"]))
        if delta > 1e-12:
            raise RuntimeError("Replayed point ceiling does not match saved fit")
        record.update(status="success",A=point["A"].tolist(),C=point["C"],B=point["B"],
                      D=point["D"].tolist(),E=point["E"].tolist(),point_replay_error=delta,
                      observed_hash=hashlib.sha256(t.tobytes()+c.tobytes()+m.tobytes()).hexdigest(),
                      diagnostics=point["diagnostics"])
    except Exception as exc:
        record["reason"]=str(exc)
        record["seconds"]=time.perf_counter()-start
        return record
    index_hasher=hashlib.sha256()
    for oldboot in legacy["bootstrap_records"]:
        b=oldboot["replication"]
        index=rng.integers(0,len(t),len(t))
        index_hasher.update(index.tobytes())
        try:
            if oldboot["status"] != "success":
                raise RuntimeError("historical_ceiling_failure:"+oldboot.get("reason","unknown"))
            a,_=joint.observed_auc(t[index],c[index],m[index],h)
            ceiling=oldboot["C0"]
            error=0.
            if refit_boot:
                fit=joint.estimate(t[index],c[index],m[index],h,s["fit_theta"])
                error=abs(fit["C"]-ceiling)
                if error > 1e-12 or np.max(np.abs(fit["A"]-a)) > 1e-12:
                    raise RuntimeError("replayed_bootstrap_does_not_match_refit")
            record["bootstrap"].append(dict(replication=b,status="success",A=a.tolist(),C=ceiling,
                                             replay_refit_error=error if refit_boot else None))
        except Exception as exc:
            record["bootstrap_failures"]+=1
            record["bootstrap"].append(dict(replication=b,status="failure",reason=str(exc)))
    assert len(record["bootstrap"]) == legacy["bootstrap_requested"]
    record["bootstrap_index_hash"]=index_hasher.hexdigest()
    record["interval_eligible"]=bool(record["bootstrap"] and record["bootstrap_failures"] == 0)
    if record["interval_eligible"]:
        record["intervals"]=joint.bootstrap_summary([r["A"] for r in record["bootstrap"]],
                                                     [r["C"] for r in record["bootstrap"]])
    record["seconds"]=time.perf_counter()-start
    return record


def pilot_phase():
    if (OUT/"pilot.json").exists():
        raise RuntimeError("Pilot already exists")
    rows=[]
    scenarios=[s for s in old_config()["estimator_scenarios"] if s["inference"]]
    for s in scenarios:
        rng=np.random.default_rng(np.random.SeedSequence([SEED,900,s["index"]]))
        t1,t2=study.draw_times(rng,s["n"],s["law"])
        t,c,_=study.observed_sample(rng,t1,t2,s["law"],s["censor"])
        m=-np.log(t1)[:,None]+rng.normal(size=s["n"])[:,None]*SIGMAS
        start=time.perf_counter()
        fresh=joint.bootstrap_joint(t,c,m,s["law"]["horizon"],s["fit_theta"],39,SEED+s["index"])
        fresh_seconds=time.perf_counter()-start
        # Timing of only the new repeated IPCW component; no main subjects used.
        bootrng=np.random.default_rng(SEED+s["index"])
        start=time.perf_counter()
        for _ in range(199):
            ix=bootrng.integers(0,len(t),len(t))
            joint.observed_auc(t[ix],c[ix],m[ix],s["law"]["horizon"])
        ipc_seconds=time.perf_counter()-start
        rows.append(dict(scenario=s["name"],fresh_39_seconds=fresh_seconds,
                         fresh_failures=fresh["failures"],new_component_199_seconds=ipc_seconds,
                         entropy=[SEED,900,s["index"]]))
    estimate=sum(r["new_component_199_seconds"]*800 for r in rows)
    write(OUT/"pilot.json",dict(rows=rows,estimated_replay_boot_seconds=estimate,
                                main_subjects_used=False,main_summaries_include_pilot=False))
    print("Estimated new bootstrap calculation cost:",round(estimate,1),"seconds",flush=True)


def freeze_phase():
    if (HERE/"CONFIG.json").exists():
        raise RuntimeError("Frozen config exists; do not replace")
    truth=json.loads((OUT/"truth.json").read_text())
    validation=json.loads((OUT/"validation.json").read_text())
    assert validation["passed"]
    verify_manifest(truth["preserved_sources"])
    config=dict(created_utc=datetime.now(timezone.utc).isoformat(),seed=SEED,sigmas=SIGMAS,
                scenario_source_hash=sha(OLD/"MAIN_CONFIG_v1.json"),
                scenarios=old_config()["estimator_scenarios"],truth_hash=sha(OUT/"truth.json"),
                protocol_hash=sha(HERE/"PROTOCOL.md"),validation_hash=sha(OUT/"validation.json"),
                code_hashes={name:sha(HERE/name) for name in ["run_joint.py","joint.py","joint_assessment.R","validate_joint.py"]},
                pilot=json.loads((OUT/"pilot.json").read_text()),
                versions=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__),
                datasets=8800,marker_assessments=26400,bootstrap_samples=477600,
                marker_bootstrap_assessments=1432800,
                coverage_mcse_at_95=float(np.sqrt(.95*.05/800)),
                scope="Primary-only retrospective paired extension; new joint outcomes; no partial-signal or survey inference")
    write(HERE/"CONFIG.json",config)
    print("Frozen joint design",flush=True)


def verify_config(config):
    assert sha(OUT/"truth.json")==config["truth_hash"]
    assert sha(HERE/"PROTOCOL.md")==config["protocol_hash"]
    for name,value in config["code_hashes"].items():
        assert sha(HERE/name)==value, "Frozen joint source changed: "+name


def main_phase(resume):
    cfg=json.loads((HERE/"CONFIG.json").read_text())
    verify_config(cfg)
    truth=json.loads((OUT/"truth.json").read_text())
    verify_manifest(truth["preserved_sources"])
    path=OUT/"replications.jsonl"
    if path.exists() and not resume:
        raise RuntimeError("Main results exist; use --resume after interruption")
    done=set()
    if path.exists():
        done={(r["scenario"],r["replication"]) for r in map(json.loads,path.read_text().splitlines())}
    scenarios={s["name"]:s for s in cfg["scenarios"]}
    with path.open("a") as f:
        for legacy in old_records():
            key=legacy["scenario"],legacy["replication"]
            if key in done:
                continue
            r=one(scenarios[key[0]],legacy)
            f.write(json.dumps(r,allow_nan=False,separators=(",",":"))+"\n")
            if key[1] % 200 == 0:
                f.flush()
                print(key[0],key[1],r["status"],flush=True)
    verify_manifest(truth["preserved_sources"])


def report_phase():
    cfg=json.loads((HERE/"CONFIG.json").read_text())
    verify_config(cfg)
    rows=[json.loads(s) for s in (OUT/"replications.jsonl").read_text().splitlines()]
    targets={(r["scenario"],r["sigma"]):r for r in json.loads((OUT/"truth.json").read_text())["rows"]}
    output=[]; diagnostics=[]
    for s in cfg["scenarios"]:
        rr=[r for r in rows if r["scenario"]==s["name"]]
        good=[r for r in rr if r["status"]=="success"]
        eligible=[r for r in good if r["interval_eligible"]]
        for j,sigma in enumerate(SIGMAS):
            target=targets[s["name"],sigma]
            for key in KEYS:
                a=np.array([r[key] if key=="C" else r[key][j] for r in good])
                err=a-target[key];sd=float(a.std(ddof=1));mse=float(np.mean(err**2))
                row=dict(scenario=s["name"],sigma=sigma,estimand=key,truth=target[key],
                         requested=len(rr),successes=len(a),failure_rate=1-len(a)/len(rr),
                         mean=float(a.mean()),bias=float(err.mean()),bias_mcse=sd/np.sqrt(len(a)),
                         empirical_sd=sd,sd_mcse=sd/np.sqrt(2*(len(a)-1)),rmse=np.sqrt(mse),
                         rmse_mcse=float(np.std(err**2,ddof=1)/np.sqrt(len(a))/(2*np.sqrt(mse))) if mse else 0.,
                         interval_requested=bool(s["inference"]),interval_eligible=len(eligible),
                         interval_production_rate=len(eligible)/len(rr) if s["inference"] else None)
                if eligible:
                    ints=[r["intervals"][j][key] for r in eligible]
                    covered=np.array([v["low"] <= target[key] <= v["high"] for v in ints])
                    p=float(covered.mean());pa=float(covered.sum()/len(rr))
                    ses=np.array([v["se"] for v in ints]);width=np.array([v["high"]-v["low"] for v in ints])
                    row.update(coverage=p,coverage_mcse=float(np.sqrt(p*(1-p)/len(eligible))),
                               successful_coverage_all_requested=pa,coverage_all_mcse=float(np.sqrt(pa*(1-pa)/len(rr))),
                               mean_se=float(ses.mean()),mean_se_mcse=float(ses.std(ddof=1)/np.sqrt(len(ses))),
                               mean_width=float(width.mean()),width_mcse=float(width.std(ddof=1)/np.sqrt(len(width))))
                output.append(row)
            av=np.array([r["A"][j] for r in good]);cv=np.array([r["C"] for r in good])
            cov=np.cov(av,cv,ddof=1)
            diag=dict(scenario=s["name"],sigma=sigma,n=len(good),
                      negative_gap_rate=float(np.mean(av>cv)),
                      empirical_covariance_AC=float(cov[0,1]),empirical_correlation_AC=float(np.corrcoef(av,cv)[0,1]),
                      mean_B_minus_C=float(np.mean([r["B"]-r["C"] for r in good])),
                      point_replay_error=max(r["point_replay_error"] for r in good))
            if eligible:
                for name in ["covariance_AC","correlation_AC","ignore_covariance_se_ratio_D","ignore_covariance_se_ratio_E"]:
                    values=[r["intervals"][j][name] for r in eligible if r["intervals"][j][name] is not None]
                    diag["mean_bootstrap_"+name]=float(np.mean(values)) if values else None
            diagnostics.append(diag)
    study.export_csv(OUT/"performance.csv",output)
    study.export_csv(OUT/"pairing_diagnostics.csv",diagnostics)
    totals=dict(datasets=len(rows),point_failures=sum(r["status"]!="success" for r in rows),
                bootstrap_requested=sum(r["bootstrap_requested"] for r in rows),
                bootstrap_attempted=sum(len(r["bootstrap"]) for r in rows),
                bootstrap_failures=sum(r["bootstrap_failures"] for r in rows),
                total_seconds=sum(r["seconds"] for r in rows))
    write(OUT/"summary.json",dict(totals=totals,performance=output,diagnostics=diagnostics))
    print(totals,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["truth","pilot","freeze","main","report"])
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    {"truth":truth_phase,"pilot":pilot_phase,"freeze":freeze_phase,
     "main":lambda:main_phase(args.resume),"report":report_phase}[args.phase]()
