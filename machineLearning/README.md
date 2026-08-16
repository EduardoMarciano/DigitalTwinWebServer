# Machine learning

Este diretório contém a criação do dataset, definição, treinamento, validação e predição dos modelos.

## Fluxo

O pipeline possui quatro etapas diretas:

1. `dataset/dataset_builder.py` constroi o dataset a partir do id do experimento informado.
3. `run_models.py` treina os modelos a partir do dataset gerado.
4. `results.py` salva parâmetros, previsões, métricas e resumos.

## Modelos implementados:
Como baseline, está sendo utilizado:
- `PersistenceModel`;
- `MovingAverageModel`.

Modelos:
- `RidgeModel`,
- `SVRModel`,
- `MLPModel`,
- `GRUModel`,
- `LSTMModel`,
- `TCNModel`,
- `RandomForestModel`,
- `XGBoostModel`.

## Execução

```bash
python3 machineLearning/run_models.py experiment_1
```
