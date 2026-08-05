# WebServer

Este diretório contém a API Spring Boot usada como sistema-alvo do projeto. A forma padrão de execução é via Docker Compose.

## Configuração

Crie o arquivo `.env` neste diretório:

```dotenv
DB_ROOT_PASSWORD=senha_root_local
DB_USERNAME=digital_twin
DB_PASSWORD=senha_local
```

## Inicializar o ambiente Docker

O Dockerfile multi-stage compila e executa a aplicação com Amazon Corretto 25. É necessário ter apenas Docker Engine com o plugin Docker Compose:

```bash
docker compose up --build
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

cAdvisor:

```text
http://localhost:8081
```
