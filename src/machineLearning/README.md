# Machine learning

This directory contains the dataset creation and the model training.

## Flow

The pipeline has four stages:

1. `dataset/building/builder.py` builds the dataset from the experiment ID.
2. `dataset/loader.py` validates the splits and assembles the feature and target matrices.
3. `run_models.py` trains the models from the generated dataset.
4. `results/` saves parameters, predictions and metrics.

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

```bash
run-models experiment_1
```

Runs the regular, combinatorial generalization, interpolation and extrapolation protocols. Use `--tuning-seconds 60` to tune the hyperparameters, or `--skip-build` to train on the dataset already built. An older dataset is refused; run without `--skip-build` to rebuild it.
