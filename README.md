# DigitalTwinWebServer

Base experimental do TCC **“Análise Comparativa de Técnicas de Aprendizagem de Máquina para Gêmeos Digitais de Servidores Web”**.

## Componentes

- `webServer/`: Servidor alvo.
- `src/loadGenerator/`: Gerador de carga.
- `src/orchestrator/`: Execução de um experimento e de um cenário.
- `src/machineLearning/`: Montagem do dataset, treinamento dos modelos e avaliação dos modelos.
- `src/seed/`: Construção do dump inicial do banco.
- `data/scenarios/`: 54 cenários.

## Pré-Requisitos

Docker e Python 3.12.

```bash
python3.12 -m venv .venv
. .venv/bin/activate
python3 -m pip install -e .
```

O `-e .` instala as dependências de `requirements.txt` e registra `src/` no
ambiente. Sem esse registro os imports entre pacotes falham.

Ele também publica os comandos do projeto, que funcionam de qualquer diretório:

| comando | o que faz |
|---|---|
| `run-experiment` | executa a campanha e, sem falhas, treina os modelos |
| `run-scenario` | sobe um cenário isolado |
| `run-workload` | aplica carga sobre um cenário já no ar |
| `build-dataset` | agrega as execuções de um experimento |
| `run-models` | constrói o dataset, treina e avalia |
| `matrix-report` / `table-report` | reconstroem os relatórios |
| `build-seed` | reconstrói o dump inicial do banco |
| `generate-initial-data` / `generate-trajectories` | congelam as entradas |

## Experimento

Para executar cenários, carga e coleta de métricas, use:

```bash
run-experiment s_01
```

Argumento: cenário. Use `dev` para cinco cenários, `dev_all` para os 54 com plano reduzido, ou `all` para todos. Acrescente `grafana` ao final para subir o Grafana e `--no-validation` para pular a validação nos modos de desenvolvimento.

Dados em `data/raw/<experiment_id>/<cenário>/`, separados por execução e faixa.

Quando a campanha termina sem nenhuma execução falha, os modelos são treinados
automaticamente e o dataset e os resultados aparecem em `data/processed/` e
`data/results/`. Com qualquer falha o treino é pulado, para não produzir um
experimento que parece completo sem ser.

## Servidor e carga isolados

Para inspecionar a aplicação sem coletar dados. Execute:

```bash
cp webServer/.env.example webServer/.env
run-scenario s_01
```

Em outro, com o cenário já no ar, execute:

```bash
run-workload 100s --nominal-users 550 --scenario-id s_01 --execution-number 1
```

## Dataset e modelos

Agrega as execuções em patamares de 10 segundos e treina os modelos:

```bash
run-models experiment_1
```

O dataset é construído automaticamente. Para gerar apenas ele, use:

```bash
build-dataset experiment_1
```

Dataset em `data/processed/<experiment_id>/` e resultados em `data/results/<experiment_id>/`.
