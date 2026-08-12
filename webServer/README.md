# WebServer

Este diretório contém a API Spring Boot usada como sistema-alvo do projeto. A forma padrão de execução é via Docker Compose.

## Configuração

Copie `.env.example` para `.env` e substitua as senhas de exemplo:

```bash
cp .env.example .env
```

## Executar um cenário

O YAML do cenário é a fonte de verdade para os limites de CPU e memória e para a configuração carregada pelo Spring. O ID do cenário é um argumento obrigatório. Para iniciar o primeiro cenário regular (`r_01`):

```bash
../.venv/bin/python run_scenario.py r_01
```

O prefixo do ID determina automaticamente o grupo e o caminho do arquivo: `r` para regular, `g` para generalização e `e` para extrapolação. Exemplos:

```bash
../.venv/bin/python run_scenario.py r_03
../.venv/bin/python run_scenario.py g_02
../.venv/bin/python run_scenario.py e_01
```

O programa usa a estrutura fixa em `data/scenarios`, valida o YAML com `PyYAML`, lê `resources.cpu_limit_cores` e `resources.memory_limit_bytes`, passa os limites ao Docker Compose e monta o mesmo YAML em `/config/scenario.yaml`. A aplicação importa esse arquivo na inicialização. Os campos de réplicas e cache permanecem documentados no YAML, mas ainda não alteram a execução nesta etapa. Instale antes as dependências descritas no `README.md` da raiz.

O Nginx é o único ponto de entrada HTTP. A porta `localhost:8080` pertence ao
proxy, e o contêiner `web-server` permanece acessível somente pela rede interna do
Compose. Na rede experimental externa, o Locust resolve apenas `nginx:80`.

O Dockerfile multi-stage compila e executa a aplicação com Amazon Corretto 25. Para a orquestração local, são necessários Python 3, as dependências fixadas em `requirements.txt`, Docker Engine e o plugin Docker Compose.

Ao encerrar `run_scenario.py`, o ambiente é destruído com `docker compose down
--volumes --remove-orphans`. Isso remove os contêineres e volumes da execução para
que um cenário posterior não reutilize estado de MariaDB, Prometheus ou Grafana.
A mesma limpeza é executada antes da subida, removendo eventuais resíduos de uma
execução anterior interrompida.

## Gerar carga com Locust

O gerador de carga possui ciclo de vida e Compose próprios no diretório `../loadGenerator`. Depois de iniciar o cenário, siga as instruções em `loadGenerator/README.md` para gerar carga contra a API pela rede compartilhada `digital-twin-experiment`.

## Coleta de métricas

O Nginx registra cada requisição em JSON Lines e propaga o mesmo identificador no
header `X-Request-ID` enviado à API e devolvido ao cliente. Durante uma execução
orquestrada, o log bruto integral fica em `nginx/requests.jsonl` dentro da própria
run. O intervalo real do Locust fica no `metadata.json`; filtragem, conversão de
unidades e agregação serão realizadas somente ao construir o dataset.

O cAdvisor utiliza um intervalo fixo de housekeeping de 1 segundo, com ajuste dinâmico desabilitado. O job `cadvisor` do Prometheus declara explicitamente um intervalo fixo de coleta de 1 segundo. Diferentemente do housekeeping do cAdvisor, o Prometheus não ajusta dinamicamente esse intervalo.

```text
cAdvisor housekeeping: 1s
Prometheus scrape:      1s
```

Essa configuração mantém a coleta uniforme entre as execuções experimentais. O cAdvisor atualiza internamente as métricas a cada segundo, e o Prometheus persiste uma amostra a cada segundo.

Os dados do Prometheus são armazenados durante o cenário no volume Docker nomeado `digital-twin-prometheus-data`, montado em `/prometheus` no contêiner. O encerramento de `run_scenario.py` remove esse volume depois que `run_experiment.py` exporta as séries para `data/raw/`.

O Grafana utiliza o volume `digital-twin-grafana-data` somente durante a execução do cenário; ele também é removido no encerramento. O datasource Prometheus e o dashboard `Digital Twin / Web Server Overview` são provisionados automaticamente pelos arquivos versionados em `observability/grafana/`. O dashboard apresenta CPU, memória por réplica, memória total agregada e tráfego de rede do serviço `web-server`.

## Links

API:

```text
http://localhost:8080
```

Swagger UI:

```text
http://localhost:8080/swagger-ui/index.html
```

Prometheus:

```text
http://localhost:9090
```

Grafana:

```text
http://localhost:3000
```

As credenciais são definidas por `GRAFANA_ADMIN_USER` e `GRAFANA_ADMIN_PASSWORD`. Quando essas variáveis não forem informadas, o ambiente local utiliza `admin` para ambos os campos.

cAdvisor:

```text
http://localhost:8081
```
