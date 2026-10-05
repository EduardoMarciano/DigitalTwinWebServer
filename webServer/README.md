# WebServer

This directory contains the Spring Boot API used as the target system. The default way to run it is through Docker Compose.

## Configuration

Copy `.env.example` to `.env` and replace the example passwords:

```bash
cp .env.example .env
```

## Run a scenario

To run a scenario, use:

```bash
run-scenario s_01
```

Examples of other scenarios:

```bash
run-scenario s_03
run-scenario s_20
run-scenario s_36
```

## Tests and coverage

To run the tests, use:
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

cAdvisor:

```text
http://localhost:8081
```
