# Load Generator

This directory contains the Locust used to generate load against the API without sharing the container or the lifecycle of the observed system.

## Prerequisite

Prepare the environment as described in the [project README](../../README.md), then start an API scenario. This process creates the shared Docker network `digital-twin-experiment`:

```bash
run-scenario s_01
```

## Run the load

In another terminal with the virtual environment activated:

```bash
run-workload --nominal-users 563 --execution-number 1
```

The required arguments are:

1. `--nominal-users`: centre of the band the AR(1) varies around;
2. `--execution-number`: selects the band's frozen trajectory.

The duration is derived from the band. The load changes every 10 s, after a 60 s warm-up at the top of the band. A final 5 s interval lets pending requests finish.

The spawn rate is not given: it is always `users / 50`, so that the full population is created in 50 s, leaving the last 10 s of the warm-up at full load. The test runs in headless mode and finishes automatically.

## Workload

Each user takes on an author from the initial dataset restored by the dump and reuses that author's existing articles, tags and comments. There are no setup requests: no author, article, tag or `article_tags` association is created, changed or removed during the run.

On each action, it draws one of the six behaviours, each with a 16.67% chance:

**1. Browse articles** — lists a page of articles and opens one of those returned.

- `GET /articles`
- `GET /articles/{id}`

**2. Search articles** — searches by an author from the initial dataset or by a title fragment and opens one of the results.

- `POST /articles/search`
- `GET /articles/{id}`

**3. Look up articles by tag** — uses one of the user's five tags to choose the page of `GET /tags`, selects a tag from the result and searches articles by its ID.

- `GET /tags`
- `POST /articles/search`

**4. Read comments** — reads the comments of one of the initial articles associated with the user.

- `GET /comments?articleId={id}`

**5. Create or delete a comment** — with a 50% chance each, posts a comment by the user's own author on one of the initial articles or removes one of the user's comments.

- `POST /comments` or `DELETE /comments/{id}`

**6. Change an own comment** — chooses one of the user's comments and performs a single maintenance action.

- `PUT /comments` or `PATCH /comments`

In behaviours 1, 2 and 3, if the page comes back empty the action ends at the first call. In behaviours 4, 5 and 6, if the user has no article or comment available the action ends without a request.

Creation and removal have the same probability and are concentrated in behaviour 5, so that the number of comments stays stable throughout the run. When the user runs out of own comments, removal produces no request and only creation occurs, which brings the set back to equilibrium.

Pagination of `GET /articles`, `GET /tags` and `POST /articles/search` draws `size` between 10 and 100 on each request. Comments are the only mutable domain: only comment `POST`, `PUT`, `PATCH` and `DELETE` change the server state during the load.

The draw is per action, not per HTTP request, and each action makes zero to two calls.
