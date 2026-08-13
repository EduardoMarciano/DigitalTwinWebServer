# Load Generator

Este diretório contém o Locust usado para gerar carga contra a API sem compartilhar o contêiner ou o ciclo de vida do sistema observado.

## Pré-requisito

Inicie primeiro um cenário da API. Esse processo cria a rede Docker compartilhada `digital-twin-experiment`:

```bash
cd ../webServer
../.venv/bin/python run_scenario.py r_01
```

## Executar a carga

Em outro terminal:

```bash
cd ../loadGenerator
../.venv/bin/python run_load_test.py 10 2 5m 1
```

Os argumentos obrigatórios são:

1. quantidade de usuários simultâneos;
2. taxa de subida em usuários por segundo;
3. duração, com sufixo `s`, `m` ou `h`;
4. período desejado entre o início das requisições de cada usuário, em segundos.

O exemplo executa 10 usuários, adiciona 2 usuários por segundo, mantém a carga por 5 minutos e tenta iniciar uma requisição por segundo para cada usuário. O teste é executado em modo headless e termina automaticamente.

Para tentar duas requisições por segundo por usuário durante 30 segundos:

```bash
../.venv/bin/python run_load_test.py 10 2 30s 0.5
```

O Locust atribui o mesmo peso às tarefas `GET /api/health` e
`GET /api/application-information`, produzindo uma distribuição esperada próxima
de 50/50 ao longo da execução. Os códigos HTTP e os campos esperados de cada
resposta são validados. O acesso ocorre sempre por `http://nginx:80`; o Locust não
compartilha a rede interna da API e não consegue acessá-la diretamente.
