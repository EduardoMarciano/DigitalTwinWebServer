#!/usr/bin/env bash

set -euo pipefail

load_generator_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [[ "$#" -ne 4 ]]; then
  echo "Usage: $0 <users> <spawn_rate> <duration> <request_period_seconds>" >&2
  echo "Example: $0 10 2 5m 1" >&2
  exit 1
fi

users="$1"
spawn_rate="$2"
duration="$3"
request_period_seconds="$4"

if [[ ! "${users}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Invalid users value: ${users}. Expected a positive integer." >&2
  exit 1
fi

if [[ ! "${spawn_rate}" =~ ^([0-9]+([.][0-9]+)?|[.][0-9]+)$ ]] || ! awk -v value="${spawn_rate}" 'BEGIN { exit !(value > 0) }'; then
  echo "Invalid spawn rate: ${spawn_rate}. Expected a number greater than zero." >&2
  exit 1
fi

if [[ ! "${duration}" =~ ^[1-9][0-9]*(s|m|h)$ ]]; then
  echo "Invalid duration: ${duration}. Expected a positive value followed by s, m, or h." >&2
  exit 1
fi

if [[ ! "${request_period_seconds}" =~ ^([0-9]+([.][0-9]+)?|[.][0-9]+)$ ]] || ! awk -v value="${request_period_seconds}" 'BEGIN { exit !(value > 0) }'; then
  echo "Invalid request period: ${request_period_seconds}. Expected a number greater than zero." >&2
  exit 1
fi

echo "Starting load test: users=${users}, spawn_rate=${spawn_rate}/s, duration=${duration}, request_period=${request_period_seconds}s."

docker compose \
  --project-directory "${load_generator_dir}" \
  run --rm locust \
  -f /mnt/locust/locustfile.py \
  --host http://web-server:8080 \
  --headless \
  --users "${users}" \
  --spawn-rate "${spawn_rate}" \
  --run-time "${duration}" \
  --request-period-seconds "${request_period_seconds}"
