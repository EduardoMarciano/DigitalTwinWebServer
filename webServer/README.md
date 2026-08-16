# WebServer

Este diretório contém a API Spring Boot usada como sistema-alvo do projeto. A forma padrão de execução é via Docker Compose.

## Configuração

Copie `.env.example` para `.env` e substitua as senhas de exemplo:

```bash
cp .env.example .env
```

## Executar um cenário

Para executar um cenário, use:

```bash
../.venv/bin/python run_scenario.py r_01
```

Exemplos de outros cenários:

```bash
../.venv/bin/python run_scenario.py r_03
../.venv/bin/python run_scenario.py g_02
../.venv/bin/python run_scenario.py e_01
```

## Testes e cobertura

Para executar os testes, use:
```bash
mvn test
```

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

```text
http://localhost:8081
```
