# DigitalTwinWebServer

Base experimental do TCC **“Análise Comparativa de Técnicas de Aprendizagem de Máquina para Gêmeos Digitais de Servidores Web”**. O projeto executa uma API backend que simula uma aplicação , gera carga com Locust e coleta métricas por cAdvisor, Prometheus e Grafana.

## Componentes

- `webServer/`: API alvo, cenários de execução e observabilidade.
- `loadGenerator/`: geração reproduzível de carga com Locust.
- `data/scenarios/`: 30 cenários regulares, 6 de generalização e 4 de extrapolação.
- `machineLearning/`: datasets, treinamento, avaliação e benchmark público dos modelos.
- `tests/`: testes Python da orquestração, dos dados e dos modelos.

## Execução rápida

Crie um ambiente virtual e instale a dependência dos scripts de automação:

```bash
python3.12 -m venv .venv
. .venv/bin/activate
.venv/bin/python -m pip install -r requirements.txt
```

O ambiente de machine learning é padronizado em Python 3.12, TensorFlow 2.19.1
e `keras-tcn` 3.5.6. O arquivo `.python-version` registra a versão do Python.

Para desenvolvimento e execução dos testes, instale também as dependências de
desenvolvimento, que incluem as dependências principais:

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pre_commit install
```

O hook instalado é executado antes de cada `git commit`. Ele corrige finais de
arquivo e espaços ao fim das linhas, valida o código Python com Ruff, formata-o
com Black, executa a suíte completa do pytest com cobertura de branches mínima
de 80% e executa os testes do `webServer` com Maven. JUnit e Spock são executados
por meio de `mvn test`; o JaCoCo interrompe o commit se a cobertura
de linhas ou de branches do código Java ficar abaixo de 80%. Para verificar todos
os arquivos manualmente:

```bash
.venv/bin/python -m pre_commit run --all-files
```

O gate Java segue este fluxo:

```text
git commit
   ↓
pre-commit
   ↓
mvn test
   ↓
JUnit + Spock
   ↓
JaCoCo
   ↓
linhas >= 80% e branches >= 80%?
   ├── sim: commit continua
   └── não: commit falha
```

Configure e inicie a API:

```bash
cd webServer
cp .env.example .env
../.venv/bin/python run_scenario.py r_01
```

Em outro terminal, execute a carga:

```bash
cd loadGenerator
../.venv/bin/python run_load_test.py 10 2 5m 1
```

Para executar o cenário e a carga em um único comando e coletar as séries do Prometheus correspondentes exatamente ao intervalo do teste:

```bash
.venv/bin/python run_experiment.py r_01 10 2 5m 1
```

Cada chamada recebe automaticamente um identificador incremental, começando por
`experiment_1`. O último número usado fica em
`data/raw/last_experiment_id.txt`; a chamada seguinte incrementa esse valor uma
única vez, mesmo quando o comando executa um lote com vários cenários.

Um ID regular executa sequencialmente as três execuções independentes daquele
cenário. Use `all` para executar o protocolo completo: três execuções para cada um
dos 30 cenários regulares e uma execução para cada cenário de generalização e
extrapolação, totalizando 100 runs com os mesmos parâmetros de carga:

```bash
.venv/bin/python run_experiment.py all 10 2 5m 1
```

Para um lote reduzido de desenvolvimento, use `dev`. Essa seleção executa
`r_01` três vezes, conforme o protocolo regular, e `g_01` e `e_01` uma vez cada,
totalizando cinco runs:

```bash
.venv/bin/python run_experiment.py dev 10 2 5m 1
```

O Grafana é opcional e não é iniciado por padrão. Para habilitá-lo, acrescente
`grafana` ao final de qualquer comando:

```bash
.venv/bin/python run_experiment.py dev 10 2 5m 1 grafana
```

Prometheus e cAdvisor continuam ativos independentemente dessa opção, pois são
necessários para a coleta experimental.

Antes de cada execução, o orquestrador imprime um banner `Digital Twin` com o ID,
o número da execução e o progresso do lote. Essa saída
pertence ao script de orquestração e não aos logs do contêiner da aplicação.

Se um cenário falhar, o erro é registrado no diretório bruto daquela execução e o
lote continua com os demais. Ao final, o programa lista as falhas e retorna código
diferente de zero caso pelo menos uma execução não tenha sido concluída.

Cada cenário usa um ambiente isolado. Ao terminar a coleta, inclusive em caso de
falha, o Compose executa `down --volumes --remove-orphans`, removendo os contêineres
e seus volumes. O próximo cenário começa sem uma pausa adicional após essa
destruição. Depois que o ambiente seguinte sobe, permanecem os 30 segundos de
estabilização anteriores à carga. Imagens Docker e cache de build podem ser
reutilizados, mas nenhum contêiner ou volume de execução é compartilhado entre
cenários. A mesma limpeza também ocorre antes de cada `up`, evitando que o primeiro
cenário reutilize resíduos de uma execução anterior.

O Locust emite marcadores UTC nos eventos reais de início e fim do teste. Depois que a API, através do Nginx, e o Prometheus ficam prontos, o orquestrador aguarda um período fixo de estabilização de 30 segundos antes de iniciar a carga. Esse período fica fora do intervalo experimental e é registrado no `metadata.json`. Em seguida, o programa consulta todas as séries brutas `container_cpu_usage_seconds_total` e `container_memory_working_set_bytes` do serviço `web-server`, preservando seus labels e amostras em passos de 1 segundo, e salva os dados imutáveis em `data/raw/<experiment_id>/<scenario_id>/<experiment_id>_<scenario_id>_execN/`, por exemplo `data/raw/experiment_1/r_01/experiment_1_r_01_exec1/`. O Nginx é o único ponto de entrada HTTP, distribui as requisições entre as réplicas por round-robin e preserva no access log integral o endereço do upstream escolhido. O arquivo fica em `nginx/requests.jsonl` dentro da run. A validação das séries por réplica, a filtragem pelo intervalo do Locust, a conversão de duração e a agregação por janelas ficam para a construção do dataset. O `metadata.json` registra `experiment_id`, `execution_number` e, para cenários regulares, o split determinístico. Timestamps permanecem registrados para auditoria, mas não agrupam mais datasets. A coleta experimental é independente das consultas usadas apenas para visualização no Grafana. Ao final, o ambiente do cenário é encerrado.

Serviços locais: Nginx em `localhost:8080`, cAdvisor em `localhost:8081`, Prometheus em `localhost:9090` e Grafana em `localhost:3000`. A API não publica porta diretamente no host.

## Construção do dataset

Para agregar todas as execuções de um experimento em janelas fixas de 5 segundos:

```bash
.venv/bin/python machineLearning/dataset/dataset_builder.py experiment_1
```

O programa cria em `machineLearning/dataset/experiment_1/` somente os CSVs que
possuem execuções válidas naquele experimento: `regular_train.csv`,
`regular_validation.csv`, `regular_test.csv`, `generalization.csv` e
`extrapolation.csv`. O split regular é materializado pelo builder por runs
completos segundo a rotação determinística; `regular.csv` não é mais gerado. O
builder deriva o instante de chegada a partir da conclusão e da duração registradas
pelo Nginx. Nas mesmas janelas de cinco segundos, agrega chegadas, throughput,
tamanhos e response time. Todos os arquivos usam o formato supervisionado
`t -> t + 1`. As features contêm os limites do cenário, `replicas`,
`cache_enabled`, a carga HTTP, a saída do serviço e CPU/memória da janela atual;
os targets contêm CPU média, memória média, response time médio e throughput da
janela seguinte. Para CPU, o builder soma as séries por núcleo dentro de cada
réplica. Para CPU e memória, ele exige exatamente as réplicas declaradas no YAML,
calcula a média aritmética entre elas em cada instante completo e depois calcula
a média temporal da janela. Instantes sem todas as séries necessárias são
descartados, e séries ausentes, duplicadas ou ambíguas invalidam a execução.
Identificadores de execução,
cenário e janela são mantidos para rastreabilidade. A ordem pseudoaleatória fixa
dos cenários está versionada em
`machineLearning/dataset/seed.py`, e runs nunca são fragmentados. O módulo também
expõe a ordem combinada opcional dos grupos externos. O `manifest.json` registra
cada arquivo, sua ordem, contagem e execuções incluídas ou ignoradas.

## Aprendizagem de máquina

Para executar as técnicas já implementadas sobre um dataset:

```bash
.venv/bin/python machineLearning/run_models.py experiment_1
```

O comando reconstrói primeiro os datasets disponíveis para o `experiment_id` e divide o grupo regular por runs completos. A rotação determinística atribui uma execução de cada cenário a `regular_train`, `regular_validation` e `regular_test`, sem dividir janelas do mesmo `run_id`. Os modelos e scalers são ajustados exclusivamente em `regular_train`; validação fica reservada à seleção e o teste regular permanece retido. Generalization e extrapolation são avaliações externas e nunca participam do ajuste ou da seleção. Os artefatos são armazenados em uma nova execução dentro de `machineLearning/results/<experiment_id>/`, sem sobrescrever resultados anteriores. Consulte `machineLearning/README.md` para conhecer o formato dos resultados e o estado de implementação das técnicas.

Cada um dos cinco lookbacks de 5, 10, 20, 40 e 80 segundos executa, quando há
amostras de treino suficientes, os seguintes modelos:

- baselines de persistência e média móvel;
- Ridge, SVR, Random Forest e XGBoost;
- MLP, GRU e LSTM com Keras e TensorFlow;
- TCN causal com `keras-tcn`.

Os métodos de inferência recebem um `PredictionInput` sem targets, evitando por
construção que os modelos consultem o gabarito durante `predict()`. Lookbacks sem
amostras de treino são ignorados e registrados no manifesto, sem interromper os
demais treinamentos.

## Benchmark público

As mesmas implementações podem ser validadas no Jena Climate, separadamente dos
experimentos do servidor:

```bash
.venv/bin/python machineLearning/benchmarks/jena_weather.py
```

O protocolo padrão usa 24 horas de histórico, horizonte de 24 horas e 6.000
janelas distribuídas cronologicamente em treino, validação e teste na proporção
70%/20%/10%. Ele prevê temperatura e pressão e reporta MAE, RMSE, R², MAE
normalizado e ganho sobre a persistência. Dados baixados e resultados do benchmark
são artefatos locais ignorados pelo Git. Esse ensaio verifica as implementações,
mas não substitui a avaliação principal nem prova competitividade com o estado da
arte, pois protocolos publicados podem usar outros horizontes, atributos e splits.

## Testes

Os testes usam pytest e ficam em `tests/`, espelhando a estrutura dos componentes
do projeto. A suíte cobre o pipeline de machine learning, incluindo a construção
dos datasets disponíveis, e a orquestração isolada dos experimentos. Execute tudo
a partir da raiz:

```bash
.venv/bin/python -m pytest --cov=machineLearning --cov=loadGenerator \
  --cov=webServer --cov=run_experiment --cov-branch \
  --cov-report=term-missing --cov-fail-under=80
```

A cobertura global deve permanecer acima de 80%. Exceções por módulo só devem ser
aceitas quando justificadas por caminhos que não possam ser exercitados de maneira
segura ou determinística.

Os testes Java do `webServer` usam JUnit para integração e Spock para testes
unitários. Execute a partir da raiz do repositório:

```bash
mvn -f webServer/pom.xml test
```

O comando gera o relatório JaCoCo e exige cobertura mínima de 80% tanto para
linhas quanto para branches. O relatório HTML fica em
`webServer/target/site/jacoco/`. Use Maven 3.9 ou superior e Java 25.
