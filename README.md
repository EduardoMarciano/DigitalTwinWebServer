# DigitalTwinWebServer

Experimental base for the undergraduate thesis **“Comparative Analysis of Machine Learning Techniques for Digital Twins of Web Servers”**.

## Components

- `webServer/`: Target server.
- `src/loadGenerator/`: Load generator.
- `src/trajectories/`: Frozen load trajectories.
- `src/orchestrator/`: Execution of an experiment and of a scenario.
- `src/machineLearning/`: Dataset assembly, model training and model evaluation.
- `src/seed/`: Construction of the initial database dump.
- `data/scenarios/`: 54 scenarios.

## Prerequisites

Docker Engine, the Docker Compose plugin and Python 3.12.9.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
cp webServer/.env.example webServer/.env
```

Replace the example passwords in `webServer/.env` before running a campaign or scenario.

The `-e .` installs the dependencies from `requirements.txt` and registers `src/` in
the environment. Without this registration, imports between packages fail.

It also publishes the project commands, which work from any directory. Use them instead
of running the `.py` files by path:

| command | what it does |
|---|---|
| `run-experiment` | runs the campaign and, without failures, trains the models |
| `run-scenario` | starts a single scenario |
| `run-workload` | applies load to a scenario that is already up |
| `run-models` | builds the dataset, trains and evaluates; `--build-only` stops after the dataset |
| `matrix-report` / `table-report` | rebuild the reports |
| `build-seed` | rebuilds the initial database dump |
| `generate-initial-data` / `generate-trajectories` | freeze the inputs |

## Experiment

To run scenarios, load and metric collection, use:

```bash
run-experiment s_01
```

Argument: scenario. Use `dev` for seven scenarios, `dev_all` for the 54 with a reduced plan, `dev_minimal` for two runs of the central scenario, or `all` for all of them. Add `--no-validation` to skip validation in the development modes, or `--no-training` to collect without training at the end. Use `--execution N` to collect only execution N of the selected plan.

Data in `data/raw/<experiment_id>/<scenario>/`, separated by execution and band.

When the campaign finishes without any failed run, the models are trained
automatically and the dataset and the results appear in `data/processed/` and
`data/results/`. With any failure, training is skipped, so as not to produce an
experiment that looks complete without being so.

## Isolated server and load

To inspect the application without collecting data. Run:

```bash
run-scenario s_01
```

In another terminal with the virtual environment activated and the scenario already up, run:

```bash
run-workload --nominal-users 563 --execution-number 1
```

## Dataset and models

Aggregates the runs into 10-second levels and trains the models:

```bash
run-models experiment_1
```

The dataset is built automatically. To generate only the dataset, use:

```bash
run-models experiment_1 --build-only
```

Dataset in `data/processed/<experiment_id>/` and results in `data/results/<experiment_id>/<training_id>/`.
