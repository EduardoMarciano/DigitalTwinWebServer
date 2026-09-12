# Machine learning

Este diretório contém a criação do dataset e o treino dos modelos.

## Fluxo

O pipeline tem quatro etapas:

1. `dataset/builder.py` constrói o dataset a partir do ID do experimento.
2. `dataset/loader.py` valida os splits e monta as matrizes de features e alvos.
3. `run_models.py` treina os modelos a partir do dataset gerado.
4. `results/` salva parâmetros, previsões e métricas.

## Modelos implementados

- `DummyRegressor` (baseline),
- `KNearestNeighboursModel`,
- `GAMModel`,
- `RidgeModel`,
- `SVRModel`,
- `MLPModel`,
- `DecisionTreeModel`,
- `RandomForestModel`,
- `XGBoostModel`.

## Execução

```bash
python3 machineLearning/run_models.py experiment_1
```

Executa os protocolos regular, generalização combinatória, interpolação e extrapolação. Use `--tuning-seconds 60` para ajustar os hiperparâmetros.
