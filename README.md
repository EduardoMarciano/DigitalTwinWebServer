# DigitalTwinWebServer

Base experimental do TCC **“Análise Comparativa de Técnicas de Aprendizagem de Máquina para Gêmeos Digitais de Servidores Web”**.

## Componentes

- `webServer/`: Servidor alvo.
- `loadGenerator/`: Gerador de carga.
- `data/scenarios/`: 40 cenários — 30 regulares, 6 de generalização e 4 de extrapolação.
- `machineLearning/`: Montagem do dataset, treinamento dos modelos e avaliação dos modelos.

## Pré-Requisitos

Docker e Python 3.12.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-dev.txt
```

## Experimento

Para executa um ou mais cenários, carga e coleta de métricas de ponta a ponta. Use:

```bash
python3 run_experiment.py r_01
```

Argumento: cenário. Use `dev` para cinco cenários, `dev_all` para os 40 com plano reduzido, ou `all` para todos. Acrescente `grafana` ao final para subir o Grafana e `--no-validation` para pular a validação nos modos de desenvolvimento.

Cada cenário é coletado uma vez por faixa, em `data/raw/<experiment_id>/<cenário>/`.

## Servidor e carga isolados

Para inspecionar a aplicação sem coletar dados. Execute:

```bash
cd webServer
cp .env.example .env
python3 run_scenario.py r_01
```

Em outro, com o cenário já no ar, execute:

```bash
cd loadGenerator
python3 workload_runner.py 200s --nominal-users 550 --scenario-id r_01 --execution-number 1
```

## Dataset e modelos

Agrega as execuções em intervalos de 5 segundos e treina os modelos:

```bash
python3 machineLearning/run_models.py experiment_1
```

O dataset é construído automaticamente. Para gerar apenas ele, use:

```bash
python3 machineLearning/dataset/dataset_builder.py experiment_1
```

Resultados em `machineLearning/results/<experiment_id>/`.
