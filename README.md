# DigitalTwinWebServer

Base experimental do TCC **“Análise Comparativa de Técnicas de Aprendizagem de Máquina para Gêmeos Digitais de Servidores Web”**. O projeto executa uma API Spring Boot sob diferentes limites de CPU e memória, gera carga com Locust e coleta métricas por cAdvisor, Prometheus e Grafana.

## Componentes

- `webServer/`: API alvo, cenários de execução e observabilidade.
- `loadGenerator/`: geração reproduzível de carga com Locust.
- `data/scenarios/`: 30 cenários regulares, 6 de generalização e 4 de extrapolação.

## Execução rápida

Configure e inicie a API:

```bash
cd webServer
cp .env.example .env
./run-scenario.sh r_01
```

Em outro terminal, execute a carga:

```bash
cd loadGenerator
./run-load-test.sh 10 2 5m 1
```

Serviços locais: API em `localhost:8080`, cAdvisor em `localhost:8081`, Prometheus em `localhost:9090` e Grafana em `localhost:3000`.
