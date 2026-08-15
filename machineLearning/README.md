# Machine learning

Este diretório contém os modelos de previsão de próximo estado do servidor.

Os modelos predizem a média de uso de CPU, a média de memória, o response time
médio e o throughput da próxima janela. Os desvios padrão de CPU e response time
da janela atual permanecem como features de entrada, mas não são targets, pois
janelas de cinco segundos contêm poucas amostras para estimar de forma robusta a
dispersão futura.

As features estáticas são limite de CPU, limite de memória, quantidade de
réplicas e estado do cache. Antes da agregação temporal, o builder soma os núcleos
de CPU dentro de cada réplica e calcula a média simples de CPU e memória entre as
réplicas declaradas no cenário. Somente instantes com todas as séries necessárias
são usados.

Todos os modelos e operações estocásticas usam a seed experimental centralizada
`RANDOM_SEED = 312` para garantir reprodutibilidade.

## Fluxo

O pipeline possui quatro etapas diretas:

1. `dataset/dataset_builder.py` reconstrói os grupos disponíveis a partir de `data/raw/`, agrega os logs de requisição do Nginx nas janelas de cinco segundos e materializa runs regulares inteiros em `regular_train.csv`, `regular_validation.csv` e `regular_test.csv`;
2. `data.py` valida os splits materializados e transforma cada grupo em cinco datasets com lookbacks de 1, 2, 4, 8 e 16 janelas;
3. `run_models.py` treina exclusivamente em `regular_train` e chama `predict()` separadamente nos splits regulares e nos grupos externos disponíveis;
4. `results.py` salva parâmetros, previsões, métricas e resumos.

Cada modelo fica isolado em seu próprio diretório e implementa necessariamente:

```python
model.train(dataset)
predictions = model.predict(dataset.prediction_input())
```

As implementações ficam agrupadas em `machineLearning/models/`, com um subpacote
por técnica. A base compartilhada por GRU, LSTM e TCN fica em
`models/temporal_neural.py`. Os testes espelham essa organização em
`tests/machineLearning/models/`.

`train()` recebe o `WindowDataset` completo somente para `regular_train`.
`predict()` aceita exclusivamente `PredictionInput`, um objeto que contém features
e identificadores, mas não expõe `targets`. A validação em tempo de execução rejeita
um `WindowDataset` completo na inferência, impedindo acesso acidental ao gabarito de
validação, teste, generalização ou extrapolação.

Os modelos neurais usam `regular_validation` somente como `validation_data` para
early stopping com paciência de 15 épocas e restauração dos melhores pesos. Os
scalers continuam ajustados apenas em `regular_train`; `regular_test` e os grupos
externos nunca participam do treinamento ou da escolha da época.

Modelos implementados:

- `PersistenceModel`;
- `MovingAverageModel`.
- `RidgeModel`, com padronização das features e targets e regularização L2 (`alpha=1.0`).
- `SVRModel`, com padronização das features e targets e um epsilon-SVR RBF por target.
- `MLPModel`, implementado em Keras 3 com backend TensorFlow, suporte multialvo nativo e padronização separada de features e targets.
- `GRUModel`, com camada recorrente GRU nativa do Keras.
- `LSTMModel`, com camada recorrente LSTM nativa do Keras.
- `TCNModel`, com convoluções causais dilatadas da biblioteca `keras-tcn`.
- `RandomForestModel`, com regressão multialvo nativa, targets padronizados para equilibrar suas diferentes escalas, 200 árvores e semente fixa.
- `XGBoostModel`, com targets padronizados, suporte multioutput nativo na estratégia `one_output_per_tree`, 200 árvores e semente fixa.

Os modelos usam as implementações nativas das bibliotecas sempre que elas preservam
a semântica experimental: `Ridge`, `SVR`, `MultiOutputRegressor`, `Pipeline` e `StandardScaler` do scikit-learn, além de Keras 3 com backend TensorFlow para os modelos neurais,
multioutput nativo no `RandomForestRegressor` e no `XGBRegressor`. Os baselines de
persistência e média móvel usam diretamente `numpy.copy` e `numpy.mean` sobre o
lookback de cada amostra. Classes como `DummyRegressor` calculam constantes globais
do treino e, portanto, não representam esses dois baselines temporais.

## Execução

```bash
.venv/bin/python machineLearning/run_models.py experiment_1
```

Uma nova execução é criada sem sobrescrever resultados anteriores:

```text
machineLearning/results/<experiment_id>/<training_id>/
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
    │   ├── svr/
    │   ├── mlp/
    │   ├── gru/
    │   ├── lstm/
    │   ├── tcn/
    │   ├── random_forest/
    │   └── xgboost/
    ├── 10_seconds/
    ├── 20_seconds/
    ├── 40_seconds/
    └── 80_seconds/
```

Cada classe salva diretamente seu modelo treinado no próprio diretório. Ridge,
SVR, Random Forest e XGBoost usam, respectivamente, `ridge.joblib`, `svr.joblib`,
`random_forest.joblib` e `xgboost.joblib`. Esses arquivos preservam também os
scalers mantidos pelas classes. MLP, GRU, LSTM e TCN usam os arquivos nativos
`mlp.keras`, `gru.keras`, `lstm.keras` e `tcn.keras`. Persistence e Moving Average
não geram artefatos porque não possuem parâmetros treináveis.

Cada subdiretório de grupo contém `metrics.json` e, quando existem amostras,
`predictions.csv`. O `summary.csv` inclui a coluna `dataset_group`, permitindo
comparar diretamente os três regimes de avaliação.

Os modelos são recarregados pela própria classe:

```python
from pathlib import Path

from machineLearning.models.random_forest import RandomForestModel

model = RandomForestModel.load_model(
    Path("machineLearning/results/<experiment_id>/<training_id>/lookbacks/5_seconds/random_forest"),
)
```

Os métodos `load_model()` dos modelos Keras retornam o `keras.Model` nativo com
arquitetura e pesos. Como `joblib` utiliza serialização Python, carregue somente
arquivos produzidos por uma execução confiável deste projeto.

Lookbacks sem nenhuma amostra em `regular_train` são ignorados antes da criação e
do treinamento dos modelos. O `run_manifest.json` registra todos os lookbacks
configurados, os efetivamente executados e os ignorados com sua justificativa.

## Benchmark público

As implementações também podem ser validadas, sem alterar suas classes, no dataset
Jena Climate usado pelo tutorial oficial de séries temporais do TensorFlow. O
adaptador usa temperatura, umidade relativa e pressão como sequência, seno/cosseno
da hora como entradas auxiliares e prevê temperatura e pressão 24 horas à frente.
O split é cronológico (70%/20%/10%), feito antes das janelas, e os resultados ficam
separados dos experimentos do TCC:

```bash
.venv/bin/python machineLearning/benchmarks/jena_weather.py
```

Por padrão são usadas 6.000 janelas distribuídas ao longo de todo o período, sem
alterar a sequência horária dentro de cada janela, com lookback de 24 horas e
horizonte de 24 horas. Use `--horizon 1` para previsão da próxima hora e
`--max-rows 0` para todas as janelas. O relatório compara MAE, RMSE, R² e MAE
normalizado, além de calcular o ganho relativo sobre a persistência. O benchmark
serve como verificação técnica; não substitui a avaliação nos dados do servidor.
