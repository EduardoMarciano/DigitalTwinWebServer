# WebServer

This directory contains the Spring Boot API used as the target system. The default way to run it is through Docker Compose.

## Configuration

Prepare the Python environment as described in the [project README](../README.md). Run the commands below from `webServer/`.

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

Use `--run-directory PATH` to choose where the Nginx and container logs are saved. Press Ctrl+C to stop the scenario and remove its containers and volumes.

## Tests and coverage

With Maven and JDK 25 installed, run:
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
