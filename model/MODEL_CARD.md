# Selected PELT configuration and limitations

## Selection evidence

Selected artifact: config/pelt.json, L1 / c=1.0 / min_size=7 / sigma_floor=0.001.
Evidence is the saved chosen setting from the supplied
PELT_GLR_Tuning_LabelMaster_union_all.ipynb chronological tune blocks. The full-series
best-F1 setting instead used min_size=5. This component deliberately follows the
TUNE-selected setting (7), not the full-series winner (5). Confirm this choice with
the team before release if a different final configuration was intended.

Saved tune-selected PELT metrics (both directions, boundary tolerance +/-3):

| Block | TP | FP | FN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| Tune | 24 | 5 | 10 | 0.828 | 0.706 | 0.762 |
| Test | 13 | 8 | 10 | 0.619 | 0.565 | 0.591 |

No setting reached 90% tune recall; the notebook used its best-F1 fallback. These
numbers are saved research outputs, not newly certified live-system metrics.

## Evaluation caveats

- Full-history offline boundary scoring, NOT causal alarm-delay evaluation.
- Both improvements and slowdowns count; direction is not checked in that scorer.
- Predictions near transient boundaries are ignored; precision does not capture
  every investigation the agent might perform.
- Original matching is greedy and can undercount valid one-to-one matches.
- Per-series cuts use labeled shift locations; shared cross-series events can cross
  folds, and full-history PELT/GLR proposals helped form the reference candidates.
- Test scores for all configurations were displayed; repeated inspection limits
  claims of an untouched independent holdout.
- Labels include rule-filled provenance text. Preserve and reconcile that status.

These caveats do not prohibit using the detector as a candidate generator. They mean
it is not established to meet the project's high-recall screening target. Preserve
false negatives/workload evidence; do not advertise older single-series 95% recall
as performance of this final nine-series setting.

## Label/schema evolution

The final supplied master contains 190 events across nine case-timer series and 57
shift labels. Earlier experiments used 164 or 56 labels; those scores are not directly
interchangeable. data/manifest.json records the exact CSV SHA-256 and provenance.

## Deployment boundaries

No model pickle is needed: PELT computes segmentation on each supplied series using
the committed configuration. Minimum segment length is seven observations. Scores,
noise estimates and boundaries can change when new history is supplied. Build causal
replay and alert deduplication separately before interpreting it as an online monitor.

## Implementation checks

The validated wrapper produced exactly the same boundaries as the supplied pelt_model.py
on all nine historical labeled series, for both L1 and L2 with c=1 and min_size=7.
Synthetic boundary/direction tests, invalid-input checks, CLI no-overwrite behavior,
and corrected-duration tests passed. The labeling interface reproduced all 190
reference candidate positions and saved a separate test annotation without altering
the final CSV. These checks verify implementation behavior, not causal accuracy.
