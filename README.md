# DigitalTwinWebServer

Base experimental do TCC **“Análise Comparativa de Técnicas de Aprendizagem de Máquina para Gêmeos Digitais de Servidores Web”**.

## Componentes

- `webServer/`: Servidor alvo.
- `loadGenerator/`: Gerador de carga.
- `data/scenarios/`: 54 cenários.
- `machineLearning/`: Montagem do dataset, treinamento dos modelos e avaliação dos modelos.

## Pré-Requisitos

Docker e Python 3.12.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements-dev.txt
```

## Experimento

Para executar cenários, carga e coleta de métricas, use:

```bash
python3 run_experiment.py s_01
```

Argumento: cenário. Use `dev` para cinco cenários, `dev_all` para os 54 com plano reduzido, ou `all` para todos. Acrescente `grafana` ao final para subir o Grafana e `--no-validation` para pular a validação nos modos de desenvolvimento.

Dados em `data/raw/<experiment_id>/<cenário>/`, separados por execução e faixa.

## Servidor e carga isolados

Para inspecionar a aplicação sem coletar dados. Execute:

```bash
cd webServer
cp .env.example .env
python3 run_scenario.py s_01
```

Em outro, com o cenário já no ar, execute:

```bash
cd loadGenerator
python3 run_workload.py 100s --nominal-users 550 --scenario-id s_01 --execution-number 1
```

## Dataset e modelos

Agrega as execuções em patamares de 10 segundos e treina os modelos:

```bash
python3 machineLearning/run_models.py experiment_1
```

O dataset é construído automaticamente. Para gerar apenas ele, use:

```bash
python3 machineLearning/dataset/builder.py experiment_1
```

Resultados em `machineLearning/results/<experiment_id>/`.
