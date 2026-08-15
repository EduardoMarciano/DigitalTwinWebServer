# WebServer

Este diretório contém a API Spring Boot usada como sistema-alvo do projeto. A forma padrão de execução é via Docker Compose.

## Configuração

Copie `.env.example` para `.env` e substitua as senhas de exemplo:

```bash
cp .env.example .env
```

## Testes e cobertura

Os testes unitários são escritos em Groovy com Spock, enquanto os testes de
integração permanecem em Java com JUnit. Para executar a mesma verificação usada
pelo pre-commit:

```bash
mvn test
```

O JaCoCo gera o relatório e exige no mínimo 80% de cobertura de linhas e 80% de
cobertura de branches; qualquer dos dois valores
abaixo do limite encerra o build e impede o commit.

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

O programa usa a estrutura fixa em `data/scenarios`, valida o YAML com `PyYAML`,
lê CPU, memória e `deployment.replicas`, aplica os limites a cada réplica e escala
o serviço `web-server` pelo Docker Compose. O mesmo YAML é montado em
`/config/scenario.yaml` e importado pela aplicação na inicialização.
`application.cache` habilita ou desabilita conjuntamente os caches locais de
entidade e de resultados de consulta do Hibernate. Instale antes as dependências
descritas no `README.md` da raiz.

O Liquibase cria a tabela `application_information` e insere a linha de ID `1` com
o nome da aplicação. `GET /api/application-information` carrega essa entidade por
nome configurado em `application.metadata.name` e, quando habilitado pelo cenário,
utiliza os caches de entidade e de resultados de consulta do Hibernate com um
provedor JCache Ehcache local à JVM. A região da entidade possui capacidade de uma
entrada, coerente com a linha singleton consultada pelo endpoint. As regiões de
resultados e timestamps do query cache também são configuradas explicitamente,
com capacidade de 1.000 entradas cada e sem expiração por tempo.
`GET /api/health` permanece separado e não aquece esses caches. O Locust atribui
o mesmo peso ao endpoint de health e ao endpoint de informações da aplicação,
produzindo uma distribuição esperada próxima de 50/50 durante a carga.

As migrações são executadas uma única vez pelo serviço Compose
`database-migration`, depois que o MariaDB está saudável. As réplicas de
`web-server` só iniciam após a conclusão bem-sucedida desse serviço e mantêm o
Liquibase desativado. Essa ordem impede que várias JVMs disputem a criação inicial
de `DATABASECHANGELOG`; o migrador não possui o label de serviço `web-server` e,
portanto, não entra nas séries experimentais da API.

O Nginx é o único ponto de entrada HTTP e atua também como balanceador. Ele usa a
descoberta DNS interna do Docker para acompanhar todas as réplicas do serviço e
distribui requisições por round-robin, método padrão do upstream. A porta
`localhost:8080` pertence ao proxy, e as réplicas de `web-server` permanecem
acessíveis somente pela rede interna do Compose. Na rede experimental externa, o
Locust resolve apenas `nginx:80`. Cada réplica mantém seu próprio cache Ehcache
local à JVM; não existe compartilhamento de entradas entre réplicas.

O proxy usa `2048` conexões por worker e o contêiner possui limite `nofile` de
`4096`, permitindo as conexões de cliente e upstream necessárias ao proxy reverso.

O Dockerfile multi-stage compila e executa a aplicação com Amazon Corretto 25. Para a orquestração local, são necessários Python 3, as dependências fixadas em `requirements.txt`, Docker Engine e o plugin Docker Compose.

Ao encerrar `run_scenario.py`, o ambiente é destruído com `docker compose down
--volumes --remove-orphans`. Isso remove os contêineres e volumes da execução para
que um cenário posterior não reutilize estado de MariaDB, Prometheus ou Grafana.
A mesma limpeza é executada antes da subida, removendo eventuais resíduos de uma
execução anterior interrompida.

## Gerar carga com Locust

O gerador de carga possui ciclo de vida e Compose próprios no diretório `../loadGenerator`. Depois de iniciar o cenário, siga as instruções em `loadGenerator/README.md` para gerar carga contra a API pela rede compartilhada `digital-twin-experiment`.

## Coleta de métricas

O Nginx registra cada requisição em JSON Lines, incluindo o endereço da réplica
selecionada, e propaga o mesmo identificador no header `X-Request-ID` enviado à
API e devolvido ao cliente. Durante uma execução
orquestrada, o log bruto integral fica em `nginx/requests.jsonl` dentro da própria
run. O intervalo real do Locust fica no `metadata.json`; filtragem, conversão de
unidades e agregação são realizadas somente ao construir o dataset.

O cAdvisor utiliza um intervalo fixo de housekeeping de 1 segundo, com ajuste dinâmico desabilitado. O job `cadvisor` do Prometheus declara explicitamente um intervalo fixo de coleta de 1 segundo. Diferentemente do housekeeping do cAdvisor, o Prometheus não ajusta dinamicamente esse intervalo.

```text
cAdvisor housekeeping: 1s
Prometheus scrape:      1s
```

Essa configuração mantém a coleta uniforme entre as execuções experimentais. O cAdvisor atualiza internamente as métricas a cada segundo, e o Prometheus persiste uma amostra a cada segundo.

Os dados do Prometheus são armazenados durante o cenário no volume Docker nomeado `digital-twin-prometheus-data`, montado em `/prometheus` no contêiner. O encerramento de `run_scenario.py` remove esse volume depois que `run_experiment.py` exporta as séries para `data/raw/`.

O Grafana utiliza o volume `digital-twin-grafana-data` somente durante a execução
do cenário; ele também é removido no encerramento. O datasource Prometheus e o
dashboard `Digital Twin / Web Server Overview` são provisionados automaticamente
pelos arquivos versionados em `observability/grafana/`. O dashboard apresenta
séries brutas de CPU e memória identificadas por réplica, a soma visual das séries
de memória e o tráfego de rede do serviço `web-server`. A deduplicação, a validação
da quantidade de réplicas e a média entre elas pertencem ao builder do dataset. O
builder soma os núcleos de CPU dentro de cada réplica, calcula a média simples de
CPU e memória entre as réplicas em cada instante completo e depois agrega a janela
de cinco segundos. Instantes incompletos e séries duplicadas não são ocultados por
uma consulta `max`.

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
