# DigitalTwinWebServer

Base experimental do TCC **“Análise Comparativa de Técnicas de Aprendizagem de Máquina para Gêmeos Digitais de Servidores Web”**. O projeto executa uma API Spring Boot sob diferentes limites de CPU e memória, gera carga com Locust e coleta métricas por cAdvisor, Prometheus e Grafana.

## Componentes

- `webServer/`: API alvo, cenários de execução e observabilidade.
- `loadGenerator/`: geração reproduzível de carga com Locust.
- `data/scenarios/`: 30 cenários regulares, 6 de generalização e 4 de extrapolação.

## Execução rápida

Crie um ambiente virtual e instale a dependência dos scripts de automação:

```bash
python3 -m venv .venv
. .venv/bin/activate
.venv/bin/python -m pip install -r requirements.txt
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

O Locust emite marcadores UTC nos eventos reais de início e fim do teste. Depois que a API e o Prometheus ficam prontos, o orquestrador aguarda um período fixo de estabilização de 60 segundos antes de iniciar a carga. Esse período fica fora do intervalo coletado e é registrado no `metadata.json`. Em seguida, o programa consulta as séries brutas `container_cpu_usage_seconds_total` e `container_memory_working_set_bytes`, em passos de 1 segundo, e salva os dados imutáveis em `data/raw/<scenario_id>/<DD_MM_AAAA_HH_MINUTO_scenario_id>/`, por exemplo `data/raw/r_01/06_08_2026_19_01_r_01/`. A coleta experimental é independente das consultas usadas apenas para visualização no Grafana. A data e a hora representam o início do orquestrador no fuso horário local. Para impedir sobrescrita, uma segunda execução do mesmo cenário iniciada no mesmo minuto é recusada. Ao final, o ambiente do cenário é encerrado.

Serviços locais: API em `localhost:8080`, cAdvisor em `localhost:8081`, Prometheus em `localhost:9090` e Grafana em `localhost:3000`.

## Construção do dataset

Para agregar todas as execuções de uma data em janelas fixas de 5 segundos:

```bash
.venv/bin/python dataset/dataset_builder.py 06_08_2026
```

O programa reconstrói `dataset/06_08_2026/dataset.csv` já no formato supervisionado `t -> t + 1`. As features contêm os limites do cenário e CPU/memória da janela atual; os targets contêm CPU/memória da janela seguinte. Identificadores de execução, cenário e janela são mantidos apenas para rastreabilidade e divisão correta dos dados. O `manifest.json` registra o schema e as execuções incluídas ou ignoradas.
