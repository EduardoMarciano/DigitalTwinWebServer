# DigitalTwinWebServer

Base experimental do TCC **“Análise Comparativa de Técnicas de Aprendizagem de Máquina para Gêmeos Digitais de Servidores Web”**. O projeto executa uma API Spring Boot sob diferentes limites de CPU e memória, gera carga com Locust e coleta métricas por cAdvisor, Prometheus e Grafana.

## Componentes

- `webServer/`: API alvo, cenários de execução e observabilidade.
- `loadGenerator/`: geração reproduzível de carga com Locust.
- `data/scenarios/`: 30 cenários regulares, 6 de generalização e 4 de extrapolação.
- `machineLearning/`: treinamento e avaliação dos modelos de previsão de próximo estado.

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
e seus volumes. O lote aguarda 60 segundos depois dessa destruição antes de iniciar
o próximo cenário. Depois que o ambiente seguinte sobe, permanecem os 60 segundos
de estabilização anteriores à carga. Imagens Docker e cache de build podem ser
reutilizados, mas nenhum contêiner ou volume de execução é compartilhado entre
cenários. A mesma limpeza também ocorre antes de cada `up`, evitando que o primeiro
cenário reutilize resíduos de uma execução anterior.

O Locust emite marcadores UTC nos eventos reais de início e fim do teste. Depois que a API e o Prometheus ficam prontos, o orquestrador aguarda um período fixo de estabilização de 60 segundos antes de iniciar a carga. Esse período fica fora do intervalo coletado e é registrado no `metadata.json`. Em seguida, o programa consulta as séries brutas `container_cpu_usage_seconds_total` e `container_memory_working_set_bytes`, em passos de 1 segundo, e salva os dados imutáveis em `data/raw/<scenario_id>/<DD_MM_AAAA_HH_MINUTO_scenario_id_execN>/`, por exemplo `data/raw/r_01/11_08_2026_19_01_r_01_exec1/`. O `metadata.json` registra `execution_number` e, para cenários regulares, o split determinístico. A coleta experimental é independente das consultas usadas apenas para visualização no Grafana. A data e a hora representam o início do orquestrador no fuso horário local. Para impedir sobrescrita, uma segunda execução com o mesmo cenário, número e minuto é recusada. Ao final, o ambiente do cenário é encerrado.

Serviços locais: API em `localhost:8080`, cAdvisor em `localhost:8081`, Prometheus em `localhost:9090` e Grafana em `localhost:3000`.

## Construção do dataset

Para agregar todas as execuções de uma data em janelas fixas de 5 segundos:

```bash
.venv/bin/python machineLearning/dataset/dataset_builder.py 06_08_2026
```

O programa cria em `machineLearning/dataset/06_08_2026/` somente os CSVs dos grupos que possuem execuções válidas naquela data: `regular.csv`, `generalization.csv` e/ou `extrapolation.csv`. Todos usam o formato supervisionado `t -> t + 1`. As features contêm os limites do cenário e CPU/memória da janela atual; os targets contêm CPU/memória da janela seguinte. Identificadores de execução, cenário e janela são mantidos apenas para rastreabilidade e divisão correta dos dados. A ordem pseudoaleatória fixa dos cenários está versionada em `machineLearning/dataset/seed.py`; runs não são fragmentados pela ordenação e as execuções regulares aparecem em ordem `exec1`, `exec2`, `exec3` dentro de cada cenário. O módulo também expõe a ordem combinada opcional dos grupos externos. O `manifest.json` registra a ordem, os datasets disponíveis e as execuções incluídas ou ignoradas.

## Aprendizagem de máquina

Para executar as técnicas já implementadas sobre um dataset:

```bash
.venv/bin/python machineLearning/run_models.py 06_08_2026
```

O comando reconstrói primeiro os datasets disponíveis na data e divide o grupo regular por runs completos. A rotação determinística atribui uma execução de cada cenário a `regular_train`, `regular_validation` e `regular_test`, sem dividir janelas do mesmo `run_id`. Os modelos e scalers são ajustados exclusivamente em `regular_train`; validação fica reservada à seleção e o teste regular permanece retido. Generalization e extrapolation são avaliações externas e nunca participam do ajuste ou da seleção. Os artefatos são armazenados em uma nova execução dentro de `machineLearning/results/`, sem sobrescrever resultados anteriores. Consulte `machineLearning/README.md` para conhecer o formato dos resultados e o estado de implementação das técnicas.

## Testes

Os testes usam pytest e ficam em `tests/`, espelhando a estrutura dos componentes
do projeto. A suíte cobre o pipeline de machine learning, incluindo a construção
dos datasets disponíveis, e a orquestração isolada dos experimentos. Execute tudo
a partir da raiz:

```bash
.venv/bin/python -m pytest
```
