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
4. período desejado entre o início das ações de cada usuário, em segundos.

O exemplo executa 10 usuários, adiciona 2 usuários por segundo, mantém a carga por 5 minutos e tenta iniciar uma ação por segundo para cada usuário. O teste é executado em modo headless e termina automaticamente.

## Workload

Cada usuário cria 1 autor e 5 tags próprios no início, por `SETUP POST /authors` e `SETUP POST /tags`, e usa apenas esses identificadores durante toda a execução. Essa preparação não entra no sorteio.

Depois, a cada ação, sorteia um dos cinco comportamentos com 20% de chance cada:

**1. Publicar artigo** — cria um artigo do próprio autor, com 1 a 5 das suas tags e corpo Lorem Ipsum de 1 a 3 parágrafos.

- `POST /articles`

**2. Navegar por artigos** — lista uma página de artigos e abre um dos retornados.

- `GET /articles`
- `GET /articles/{id}`

**3. Pesquisar artigos** — busca por autor, por tag ou por fragmento de título e abre um dos resultados.

- `POST /articles/search`
- `GET /articles/{id}`

**4. Gerenciar artigo próprio** — escolhe um artigo seu e executa uma única ação de manutenção.

- `PUT /articles` ou `PATCH /articles` ou `DELETE /articles/{id}`

**5. Interagir por comentários** — lê os comentários de um artigo seu e faz uma única operação sobre eles.

- `GET /comments?articleId={id}`
- seguido de `POST /comments` ou `PUT /comments` ou `PATCH /comments` ou `DELETE /comments/{id}`

Nos comportamentos 2 e 3, se a página vier vazia a ação termina na primeira chamada. Nos comportamentos 4 e 5, se o usuário ainda não tiver artigos a ação recai em `POST /articles`.

O sorteio é por ação, não por requisição HTTP, e cada ação faz de uma a duas chamadas.
