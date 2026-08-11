# Machine learning

Este diretório contém os modelos de previsão de próximo estado do servidor.

Os modelos predizem a média de uso de CPU e a média de memória da próxima janela.
O desvio padrão de CPU da janela atual permanece como feature de entrada, mas não
é um target, pois janelas de cinco segundos contêm poucas amostras para estimar de
forma robusta a dispersão futura.

## Fluxo

O pipeline possui quatro etapas diretas:

1. `dataset/dataset_builder.py` reconstrói somente os grupos que possuem execuções válidas na data a partir de `data/raw/`;
2. `data.py` atribui runs regulares inteiros aos splits determinísticos de treino, validação e teste e transforma cada grupo em cinco datasets com lookbacks de 1, 2, 4, 8 e 16 janelas;
3. `run_models.py` treina exclusivamente em `regular_train` e chama `predict()` separadamente nos splits regulares e nos grupos externos disponíveis;
4. `results.py` salva parâmetros, previsões, métricas e resumos.

Cada modelo fica isolado em seu próprio diretório e implementa necessariamente:

```python
model.train(dataset)
predictions = model.predict(dataset.prediction_input())
```

`train()` recebe o `WindowDataset` completo somente para `regular_train`.
`predict()` aceita exclusivamente `PredictionInput`, um objeto que contém features
e identificadores, mas não expõe `targets`. A validação em tempo de execução rejeita
um `WindowDataset` completo na inferência, impedindo acesso acidental ao gabarito de
validação, teste, generalização ou extrapolação.

Modelos implementados:

- `PersistenceModel`;
- `MovingAverageModel`.
- `RidgeModel`, com padronização das features e regularização L2 (`alpha=1.0`).
- `RandomForestModel`, com regressão multialvo nativa, 200 árvores e semente fixa.
- `XGBoostModel`, com suporte multioutput nativo na estratégia `one_output_per_tree`, 200 árvores e semente fixa.

Os modelos usam as implementações nativas das bibliotecas sempre que elas preservam
a semântica experimental: `Ridge`, `Pipeline` e `StandardScaler` do scikit-learn,
multioutput nativo no `RandomForestRegressor` e no `XGBRegressor`. Os baselines de
persistência e média móvel usam diretamente `numpy.copy` e `numpy.mean` sobre o
lookback de cada amostra. Classes como `DummyRegressor` calculam constantes globais
do treino e, portanto, não representam esses dois baselines temporais.

## Execução

```bash
.venv/bin/python machineLearning/run_models.py 06_08_2026
```

Uma nova execução é criada sem sobrescrever resultados anteriores:

```text
machineLearning/results/<dataset_date>/<training_id>/
├── run_manifest.json
├── summary.json
├── summary.csv
└── lookbacks/
    ├── 5_seconds/
    │   ├── persistence/
    │   │   ├── parameters.json
    │   │   ├── regular_train/
    │   │   ├── regular_validation/
    │   │   ├── regular_test/
    │   │   ├── generalization/
    │   │   └── extrapolation/
    │   ├── moving_average/
    │   ├── ridge/
    │   ├── random_forest/
    │   └── xgboost/
    ├── 10_seconds/
    ├── 20_seconds/
    ├── 40_seconds/
    └── 80_seconds/
```

Cada combinação de modelo e lookback contém `parameters.json`. Cada subdiretório de grupo contém `metrics.json` e, quando existem amostras, `predictions.csv`. O `summary.csv` inclui a coluna `dataset_group`, permitindo comparar diretamente os três regimes de avaliação.

Lookbacks sem nenhuma amostra em `regular_train` são ignorados antes da criação e
do treinamento dos modelos. O `run_manifest.json` registra todos os lookbacks
configurados, os efetivamente executados e os ignorados com sua justificativa.
