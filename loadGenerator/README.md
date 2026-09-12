# Load Generator

Este diretório contém o Locust usado para gerar carga contra a API sem compartilhar o contêiner ou o ciclo de vida do sistema observado.

## Pré-requisito

Inicie primeiro um cenário da API. Esse processo cria a rede Docker compartilhada `digital-twin-experiment`:

```bash
cd ../webServer
python3 run_scenario.py s_01
```

## Executar a carga

Em outro terminal:

```bash
cd ../loadGenerator
python3 run_workload.py 100s --nominal-users 550 --scenario-id s_01 --execution-number 1
```

Os argumentos obrigatórios são:

1. duração, com sufixo `s`, `m` ou `h`;
2. `--nominal-users`: faixa em torno da qual o AR(1) varia;
3. `--scenario-id`: identifica o cenário;
4. `--execution-number`: escolhe a trajetória fixada da faixa.

A carga muda a cada 10 s, após 30 s de aquecimento no nominal.

A taxa de subida não é informada: é sempre `usuários / 4`, de modo que a população completa seja criada em cerca de quatro segundos. O teste roda em modo headless e termina automaticamente.

## Workload

Cada usuário assume um autor do dataset inicial restaurado pelo dump e reutiliza os artigos, as tags e os comentários já existentes desse autor. Não há requisições de preparação: nenhum autor, artigo, tag ou associação `article_tags` é criado, alterado ou removido durante a execução.

A cada ação, sorteia um dos seis comportamentos com 16,67% de chance cada:

**1. Navegar por artigos** — lista uma página de artigos e abre um dos retornados.

- `GET /articles`
- `GET /articles/{id}`

**2. Pesquisar artigos** — busca por autor do dataset inicial ou por fragmento de título e abre um dos resultados.

- `POST /articles/search`
- `GET /articles/{id}`

**3. Consultar artigos por tag** — usa uma das cinco tags do usuário para escolher a página de `GET /tags`, seleciona uma tag do resultado e busca artigos pelo ID dela.

- `GET /tags`
- `POST /articles/search`

**4. Ler comentários** — lê os comentários de um dos artigos iniciais associados ao usuário.

- `GET /comments?articleId={id}`

**5. Criar ou deletar comentário** — com 50% de chance cada, publica um comentário do próprio autor em um dos artigos iniciais ou remove um comentário seu.

- `POST /comments` ou `DELETE /comments/{id}`

**6. Alterar comentário próprio** — escolhe um comentário seu e executa uma única ação de manutenção.

- `PUT /comments` ou `PATCH /comments`

Nos comportamentos 1, 2 e 3, se a página vier vazia a ação termina na primeira chamada. Nos comportamentos 4, 5 e 6, se o usuário não tiver artigo ou comentário disponível a ação termina sem requisição.

Criação e remoção têm a mesma probabilidade e ficam concentradas no comportamento 5, de modo que a quantidade de comentários permanece estável ao longo da execução. Quando o usuário fica sem comentários próprios, a remoção não produz requisição e apenas a criação ocorre, o que devolve o conjunto ao equilíbrio.

A paginação de `GET /articles`, `GET /tags` e `POST /articles/search` sorteia `size` entre 10 e 100 a cada requisição. Comentários são o único domínio mutável: apenas `POST`, `PUT`, `PATCH` e `DELETE` de comentário alteram o estado do servidor durante a carga.

O sorteio é por ação, não por requisição HTTP, e cada ação faz de zero a duas chamadas.
