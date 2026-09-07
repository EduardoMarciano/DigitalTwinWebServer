# Machine learning

Este diretório contém a criação do dataset e o treino dos modelos.

## Fluxo

O pipeline tem quatro etapas:

1. `dataset/dataset_builder.py` constroi o dataset a partir do id do experimento.
2. `data.py` valida os splits e monta as matrizes de features e alvos.
3. `run_models.py` treina os modelos a partir do dataset gerado.
4. `results.py` salva parâmetros, previsões e métricas.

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
