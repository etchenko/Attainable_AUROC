"""Saved full-refit NHANES development fits and prespecified sensitivities."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import pandas as pd

from fast import reference
import survey

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT/'outputs/derived_public_analysis.csv'


def plain(x):
    if isinstance(x, np.ndarray): return x.tolist()
    if isinstance(x, np.generic): return x.item()
    if isinstance(x, reference.Specification):
        return dict(horizon=x.horizon, cuts=x.cuts, embedding=x.embedding,
                    late_interaction=x.late_interaction)
    raise TypeError(type(x).__name__)


def settings():
    return dict(primary=(reference.Specification(), None),
      centered=(reference.Specification(embedding='centered'), None),
      finer_time=(reference.Specification(cuts=(0,12,24,36,48,60,72,84,96,108,121)), None),
      late_age=(reference.Specification(late_interaction=True), None),
      horizon119=(reference.Specification(horizon=119, cuts=(0,12,24,48,72,96,120)), None),
      horizon121=(reference.Specification(horizon=121, cuts=(0,12,24,48,72,96,122)), None),
      missing_primary=(reference.Specification(), 'primary'),
      missing_competing=(reference.Specification(), 'competing'))


def diagnostics(frame, data, result):
    spec = data.layout.spec
    f = frame.loc[frame.domain]
    predictions = reference.probabilities(result['fitted']['parameters'], np.arange(40.,80.), spec)
    cumulative = np.cumsum(predictions['event'], axis=1)
    rows = []
    groupings = [('overall', np.ones(len(f), bool))]
    for lo in [40,50,60,70]:
        groupings.append((f'age{lo}_{lo+9}', (f.age >= lo)&(f.age <= min(lo+9,79))))
    for cycle in sorted(f.cycle.unique()):
        groupings.append((f'cycle{int(cycle)}', f.cycle == cycle))
    for name, use in groupings:
        g = f.loc[use]
        if not len(g): continue
        agew = np.bincount((g.age.to_numpy()-40).astype(int), weights=g.weight, minlength=40)
        for t in [0,12,24,48,72,96,spec.horizon]:
            if t > spec.horizon: continue
            for cause in [1,2]:
                observed = float(g.weight[(g.cause == cause)&(g.month <= t)].sum()/g.weight.sum())
                predicted = float(agew @ cumulative[:,t,cause-1]/agew.sum())
                rows.append(dict(group=name, month=t, cause=cause, observed=observed,
                                 fitted=predicted, residual=observed-predicted, n=len(g)))
    return rows


def run(name, output):
    output.mkdir(parents=True, exist_ok=False)
    spec, assignment = settings()[name]
    started = time.perf_counter()
    frame = survey.nhanes_frame(SOURCE, spec.horizon, assignment)
    data = survey.prepare(frame, spec)
    result = survey.analyze(data)
    diag = diagnostics(frame, data, result)
    pd.DataFrame(diag).to_csv(output/'observable_fit.csv', index=False)
    arrays = {k: result.pop(k) for k in ['replicates','replicate_parameters','factors',
                                        'replicate_max_scores','replicate_iterations','total_stats']}
    np.savez_compressed(output/'all_refits.npz', **arrays)
    result.update(setting=name, specification=spec,
                  status='Development fit; intervals experimental pending separate survey validation',
                  source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  runtime_seconds=time.perf_counter()-started)
    # Selected full-data numerical refinements, including effect on gap and ratio.
    layout = data.layout; law = layout.law(result['fitted']['parameters'], arrays['total_stats'])
    from fast import fast_ceiling
    refinements = []
    for t, theta in enumerate(survey.THETA):
        refined = fast_ceiling(law, theta, 512)
        difference = abs(refined-result['estimates'][t,1])
        se = np.sqrt(result['covariance'][t,1,1])
        refinements.append(dict(theta=theta, C128=result['estimates'][t,1], C512=refined,
                                difference=difference, se=se,
                                below_one_percent_se=bool(difference < .01*se)))
    result['numerical_refinement'] = refinements
    (output/'RESULTS.json').write_text(json.dumps(result, default=plain, indent=2)+'\n')
    print(json.dumps(dict(setting=name, runtime=result['runtime_seconds'],
                         failures=len(result['failures']), estimates=result['estimates'],
                         CI_low=result['low'], CI_high=result['high'],
                         refinement=refinements), default=plain), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--setting', choices=list(settings()), required=True)
    parser.add_argument('--output', type=Path, required=True)
    a = parser.parse_args(); run(a.setting, a.output.resolve())
