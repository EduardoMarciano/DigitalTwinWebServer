# WebServer

Este diretório contém a API Spring Boot usada como sistema-alvo do projeto. A forma padrão de execução é via Docker Compose.

## Configuração

Crie o arquivo `.env` neste diretório:

```dotenv
DB_ROOT_PASSWORD=senha_root_local
DB_USERNAME=digital_twin
DB_PASSWORD=senha_local
```

## Executar um cenário

O YAML do cenário é a fonte de verdade para os limites de CPU e memória e para a configuração carregada pelo Spring. O ID do cenário é um argumento obrigatório. Para iniciar o primeiro cenário regular (`r_01`):

```bash
./run-scenario.sh r_01
```

O prefixo do ID determina automaticamente o grupo e o caminho do arquivo: `r` para regular, `g` para generalização e `e` para extrapolação. Exemplos:

```bash
./run-scenario.sh r_03
./run-scenario.sh g_02
./run-scenario.sh e_01
```

O script usa a estrutura fixa em `data/scenarios`, lê `resources.cpu_limit_cores` e `resources.memory_limit_bytes`, passa os limites ao Docker Compose e monta o mesmo YAML em `/config/scenario.yaml`. A aplicação importa esse arquivo na inicialização. Os campos de réplicas e cache permanecem documentados no YAML, mas ainda não alteram a execução nesta etapa.

O Dockerfile multi-stage compila e executa a aplicação com Amazon Corretto 25. É necessário ter apenas Docker Engine com o plugin Docker Compose.

## Gerar carga com Locust

O gerador de carga possui ciclo de vida e Compose próprios no diretório `../loadGenerator`. Depois de iniciar o cenário, siga as instruções em `loadGenerator/README.md` para gerar carga contra a API pela rede compartilhada `digital-twin-experiment`.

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

cAdvisor:

```text
http://localhost:8081
```
