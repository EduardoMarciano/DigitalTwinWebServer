#!/usr/bin/env bash

set -euo pipefail

web_server_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repository_dir="$(cd "${web_server_dir}/.." && pwd)"

if [[ "$#" -ne 1 ]]; then
  echo "Usage: $0 <scenario_id>" >&2
  echo "Example: $0 r_03" >&2
  exit 1
fi

requested_scenario_id="$1"

if [[ ! "${requested_scenario_id}" =~ ^([rge])_([0-9]{2})$ ]]; then
  echo "Invalid scenario ID: ${requested_scenario_id}. Expected formats: r_03, g_02, or e_01." >&2
  exit 1
fi

scenario_number="${BASH_REMATCH[2]}"

case "${BASH_REMATCH[1]}" in
  r)
    scenario_group="regular"
    ;;
  g)
    scenario_group="generalization"
    ;;
  e)
    scenario_group="extrapolation"
    ;;
esac

scenario_file="${repository_dir}/data/scenarios/${scenario_group}/${scenario_group}_${scenario_number}.yaml"

if [[ ! -f "${scenario_file}" ]]; then
  echo "Scenario not found: ${scenario_file}" >&2
  exit 1
fi

read_yaml_value() {
  local section="$1"
  local key="$2"

  awk -v section="${section}" -v key="${key}" '
    /^[^[:space:]#][^:]*:/ {
      current_section = $1
      sub(/:$/, "", current_section)
    }
    current_section == section && $1 == key ":" {
      $1 = ""
      sub(/^[[:space:]]+/, "")
      print
      exit
    }
  ' "${scenario_file}"
}

scenario_id="$(read_yaml_value scenario id)"
cpu_limit="$(read_yaml_value resources cpu_limit_cores)"
memory_limit="$(read_yaml_value resources memory_limit_bytes)"

if [[ "${scenario_id}" != "${requested_scenario_id}" || ! "${cpu_limit}" =~ ^[0-9]+([.][0-9]+)?$ || ! "${memory_limit}" =~ ^[0-9]+$ ]]; then
  echo "Invalid scenario: id, cpu_limit_cores, and memory_limit_bytes are required." >&2
  exit 1
fi

compose_env_file="$(mktemp)"
trap 'rm -f "${compose_env_file}"' EXIT

{
  printf 'SCENARIO_FILE=%s\n' "${scenario_file}"
  printf 'SCENARIO_CPU_LIMIT_CORES=%s\n' "${cpu_limit}"
  printf 'SCENARIO_MEMORY_LIMIT_BYTES=%s\n' "${memory_limit}"
} > "${compose_env_file}"

echo "Starting ${scenario_id}: CPU=${cpu_limit}, memory=${memory_limit} bytes (replicas are ignored at this stage)."
docker compose \
  --project-directory "${web_server_dir}" \
  --env-file "${web_server_dir}/.env" \
  --env-file "${compose_env_file}" \
  up --build
