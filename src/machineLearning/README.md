# Machine learning

This directory contains the dataset creation and the model training.

## Flow

The pipeline has four stages:

1. `dataset/building/builder.py` builds the dataset from the experiment ID.
2. `dataset/loader.py` validates the splits and assembles the feature and target matrices.
3. `run_models.py` trains the models from the generated dataset.
4. `results/` saves parameters, predictions and metrics.

![Data split in the four evaluation protocols](../../data/assets/evaluation_protocols.png)

## Implemented models

- `DummyRegressor` (baseline),
- `KNearestNeighboursModel`,
- `GAMModel`,
- `RidgeModel`,
- `SVRModel`,
- `MLPModel`,
- `DecisionTreeModel`,
- `RandomForestModel`,
- `XGBoostModel`.

## Execution

Prepare the environment as described in the [project README](../../README.md).

```bash
run-models experiment_1_desktop
```

Runs the regular, combinatorial generalization, interpolation and extrapolation protocols. Use `--tuning-seconds 60` for a 60-second search budget per model and fold, or omit it to use default hyperparameters. Add `--skip-build` to train on the dataset already built. A dataset with an incompatible schema is refused; run without `--skip-build` to rebuild it.

For parallel training, add `--processes N` and optionally `--memory-budget-gb G` to limit combined training memory reservations. N must not exceed the number of available physical CPU cores. The study used `--tuning-seconds 3600 --processes 64 --memory-budget-gb 300`.
