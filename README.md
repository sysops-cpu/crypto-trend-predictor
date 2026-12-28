# Time-series classification · Can the model see the future?

This repository started as a crypto direction classifier. The most useful lesson for my current ML work is simpler. Can an evaluation look convincing even when the underlying data is a random walk?

**Yes. A feature that reads four future observations scores 71.36% on one synthetic run. The time-aware evaluator rejects every row that uses it.** No market data or financial service is involved.

## Reproduce the check

Use Python 3.12. There are no third-party dependencies.

```sh
python temporal_audit.py
python -m unittest -v
```

| Feature | Latest observation at prediction time t | Timing violations | Result |
|---|---|---:|---|
| Trailing change | t | 0 | 45.10% held-out accuracy |
| Centered change | t + 4 | 2,382 | Rejected. A deliberately unchecked score gives 71.36%. |

The [experiment](temporal_audit.py) simulates 2,400 independent up/down steps using seed 1729. The target asks if the level is higher five observations later. A one-feature classifier picks its direction convention on the training set. The two runs share the same 1,586 training and 796 evaluation timestamps.

### Two ways to leak information

1. **Future observations in the input.** The trailing feature subtracts the level at t − 9 from the level at t. Shifting both endpoints forward four steps lets the feature observe four of the five steps used in the label. A chronological split cannot fix that.
2. **Unfinished outcomes at the cutoff.** Training stops just before observation 1,600. The labels at 1,595 through 1,599 still depend on future observations. The split excludes all five rows before fitting.

The [tests](test_temporal_audit.py) mutate the future and check which earlier features change. They also reject a single late feature, a pending training label or a missing partition. The evaluation windows overlap, so the scores are a demonstration of timing errors on one path. They do not measure forecasting ability.

## Project history

The [original project notes](https://github.com/sysops-cpu/crypto-trend-predictor/blob/5d0cd725dd0ca1d89527acf3affe07a592616447/README.md) describe an earlier Streamlit and XGBoost concept. That snapshot omitted the notebook, dashboard source, model and screenshot. The reproducible work in this repository is the standalone time audit.

[Real-data semiconductor evaluation](https://github.com/sysops-cpu/ai-pivot) · [AI infrastructure lab](https://sysops-cpu.github.io/ai-infrastructure-lab/)

Independent, AI-assisted evaluation by Haris Papadopoulos.
