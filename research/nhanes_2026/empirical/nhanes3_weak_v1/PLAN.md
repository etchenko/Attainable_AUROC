# NHANES III weak-dependence empirical assessment

17 October 2026. User authorizes investigating an empirical example with a
lower ceiling at independence/weak dependence and assessing whether it merits
inclusion. Existing NHANES findings and independent generated examples are
known. This is exploratory, not an unseen-data confirmation. Record all fixed
analyses and fit failures. Preserve all prior scientific sources and outputs.

## Scientific choice before new ceiling estimation

Use NHANES III1988–1994 linked to the2019 public mortality release. This
extends follow-up while retaining the existing heart/cerebrovascular endpoint,
interview origin, all-noncase controls and principal ages70–79, sensitivity65–79.
Fit ages40–79. No disease subgroup, alternate primary-cause grouping, older
top-coded ages or oracle restriction will be chosen to manufacture a lower C.
The longest primary candidate is recorded<=300months (25years). Verify complete
living support beyond300 before fitting. If not supported, use the greatest
whole-year endpoint<=300 with living support strictly beyond it, document the
calendar-driven change before fitting. No censoring extrapolation.

Read official adult/LMF files and field layouts; verify one-to-one identifiers,
age units, survey phase1/2, six-year interview weights WTPFQX6, and complete
SDPSTRA6/SDPPSU6 design. The older continuous-NHANES reader/weights must not be
applied to III. Audit missing eligibility/cause/time and public substitutions.
Retain all positive-weight adult interview design records outside the domain.

Oracle Z=(T1,age), marginalizing survey phase conditional on age and latent
primary time, just as cycle was marginalized previously. Event hazards and
supplied Clayton dependence condition on age+phase. Primary theta=0; weak
sensitivities .25,.5,1. Theta2/4 retained only as secondary stronger-dependence
comparators. Never present them as evidence for a weak-dependence ceiling.

Fit separate cause/phase piecewise exponential baselines, common natural age
splines (internal50/60/70, boundaries40/79) and linear age/time interactions
after60/120/180/240months. Primary baseline cutpoints0/24/60/120/180/240/301,
with the final edge adjusted to a calendar-driven shorter horizon if needed.
Use the integrated monthly-bin likelihood, retaining zero-month deaths and
the previous explicit within-bin convention. Matched10-/15-year endpoints
use the same cohort/law/marker/oracle, not a different fitted short study.

Fixed nuisance sensitivities: static age effects; finer time baselines at
0/12/24/48/60/72/96/120/144/180/216/240/270/final; full spline/time interactions;
common time baselines plus phase intercept; centered month completion; extreme
unknown-cause assignments to primary or competing; endpoint one month lower
or higher if living support permits. Report every set, not just a preferred C.

## Evaluation and inclusion decision

Save A,C,D=C−A,E=A/C, observed/fitted incidence and age AUC at each horizon,
domain and supplied theta. Each survey deletion refits both hazards and
age/phase masses. Keep joint covariance and exploratory transformed JKn
intervals with represented-domain degrees of freedom; a required failure
suppresses its interval set. Existing coverage deficits remain, and no new
coverage validation or general inferential theorem is implied.

Before empirical ceilings, check known-law likelihood/gradient/recovery,
posterior mixing, independent quadrature and information order; freeze exact
source/dependency/input hashes. After fitting, independently check weighted
pairs, all covariance/interval arithmetic, raw-record deletion replays,
numerical refinement and an independently coded R likelihood. Reproduce the
primary full/deletion analysis from a fresh tree.

Assess inclusion on scientific usefulness and credibility, not just whether C
falls below an attractive cutoff. A reduction of at least .05 from one at
independence (C<=.95) is the predeclared numerical-impact flag, not a hypothesis
test, fit-validity threshold or selection rule for changing the model. Also
assess A/C−A, sampling/nuisance sensitivity, event counts, internal fit,
historical relevance and extra manuscript length. Report an unhelpful result
if the flag fails. A material numerical result with substantial model concerns
may merit only a supplement illustration. Do not describe a larger ratio as
better prediction, efficiency or clinical utility. Explain comparisons that
change cohorts separately from matched horizons within this cohort.

Deliver an audited report and inclusion recommendation, update staging and
evidence records, and integrate only if the evidence warrants the added scope.
No submission, public release or external contact is authorized or necessary.
