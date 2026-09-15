# Metadata Scenarios Summary

## Regular

| ID | CPU cores | Memory | Replicas | Cache enabled |
|---|---:|---|---:|---|
| s_01 | 0.5 | 512 MB | 1 | true |
| s_02 | 0.5 | 512 MB | 1 | false |
| s_03 | 0.5 | 512 MB | 2 | true |
| s_04 | 0.5 | 512 MB | 2 | false |
| s_05 | 0.5 | 512 MB | 3 | true |
| s_06 | 0.5 | 512 MB | 3 | false |
| s_07 | 0.5 | 768 MB | 1 | true |
| s_08 | 0.5 | 768 MB | 1 | false |
| s_09 | 0.5 | 768 MB | 2 | true |
| s_10 | 0.5 | 768 MB | 2 | false |
| s_11 | 0.5 | 768 MB | 3 | true |
| s_12 | 0.5 | 768 MB | 3 | false |
| s_13 | 0.5 | 1024 MB | 1 | true |
| s_14 | 0.5 | 1024 MB | 1 | false |
| s_15 | 0.5 | 1024 MB | 2 | true |
| s_16 | 0.5 | 1024 MB | 2 | false |
| s_17 | 0.5 | 1024 MB | 3 | true |
| s_18 | 0.5 | 1024 MB | 3 | false |
| s_19 | 1 | 512 MB | 1 | true |
| s_20 | 1 | 512 MB | 1 | false |
| s_21 | 1 | 512 MB | 2 | true |
| s_22 | 1 | 512 MB | 2 | false |
| s_23 | 1 | 512 MB | 3 | true |
| s_24 | 1 | 512 MB | 3 | false |
| s_25 | 1 | 768 MB | 1 | true |
| s_26 | 1 | 768 MB | 1 | false |
| s_27 | 1 | 768 MB | 2 | true |
| s_28 | 1 | 768 MB | 2 | false |
| s_29 | 1 | 768 MB | 3 | true |
| s_30 | 1 | 768 MB | 3 | false |
| s_31 | 1 | 1024 MB | 1 | true |
| s_32 | 1 | 1024 MB | 1 | false |
| s_33 | 1 | 1024 MB | 2 | true |
| s_34 | 1 | 1024 MB | 2 | false |
| s_35 | 1 | 1024 MB | 3 | true |
| s_36 | 1 | 1024 MB | 3 | false |
| s_37 | 1.5 | 512 MB | 1 | true |
| s_38 | 1.5 | 512 MB | 1 | false |
| s_39 | 1.5 | 512 MB | 2 | true |
| s_40 | 1.5 | 512 MB | 2 | false |
| s_41 | 1.5 | 512 MB | 3 | true |
| s_42 | 1.5 | 512 MB | 3 | false |
| s_43 | 1.5 | 768 MB | 1 | true |
| s_44 | 1.5 | 768 MB | 1 | false |
| s_45 | 1.5 | 768 MB | 2 | true |
| s_46 | 1.5 | 768 MB | 2 | false |
| s_47 | 1.5 | 768 MB | 3 | true |
| s_48 | 1.5 | 768 MB | 3 | false |
| s_49 | 1.5 | 1024 MB | 1 | true |
| s_50 | 1.5 | 1024 MB | 1 | false |
| s_51 | 1.5 | 1024 MB | 2 | true |
| s_52 | 1.5 | 1024 MB | 2 | false |
| s_53 | 1.5 | 1024 MB | 3 | true |
| s_54 | 1.5 | 1024 MB | 3 | false |

### Summary

- Total scenarios: 54
- CPU cores: 0.5, 1, 1.5 — 18 scenarios each.
- Memory: 512 MB, 768 MB, 1024 MB — 18 scenarios each.
- Replicas: 1, 2 and 3 — 18 scenarios each.
- Cache enabled: true and false — 27 scenarios each.

## Catalogs

The scenario number is a mixed-radix counter over CPU, memory, replicas and cache,
cache being the least significant digit. Catalog 4 adds the third replica level to
that counter, which shifts every number above `s_04`. `catalog_v4_mapping.json` holds
the v3 to v4 correspondence; `experiment_104` was collected under catalog 3 and must
be translated through that map before being read as catalog 4.

## Evaluation protocols

These 54 configurations are the whole catalog. Every protocol is a partition
of them; there is no separate scenario group.

- `regular` keeps the execution-level split: every configuration trains, and a
  held-out execution is scored.
- `combinatorial_generalization` withholds one complete configuration per fold,
  54 folds in total (leave-one-configuration-out).
  Each held-out configuration contributes all eight executions to its test
  fold; the others use execution 5 for validation.
- `extrapolation` withholds one extreme level of an ordered factor per fold:
  18 configurations test, 36 train. Today that is CPU 0.5 and 1.5 cores,
  memory 512 MB and 1024 MB, and 1 and 3 replicas — six folds.
- `interpolation` withholds the central level of an ordered factor per fold,
  with the same 18/36 shape. Today that is CPU 1 core, memory 768 MB and 2
  replicas — three folds.

Cache carries only two levels, so holding one out leaves a single level in
training. It qualifies for neither protocol.
