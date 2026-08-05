# Metadata Scenarios Summary

## Regular

| File | ID | Name | CPU cores | Memory | Memory bytes | Replicas | Cache enabled | Cache implementation |
|---|---|---|---:|---|---:|---:|---|---|
| regular/regular_01.yaml | r_01 | cpu1_ram512mb_rep1_cache_on | 1 | 512 MB | 536870912 | 1 | true | hibernate_second_level_cache |
| regular/regular_02.yaml | r_02 | cpu1_ram512mb_rep2_cache_on | 1 | 512 MB | 536870912 | 2 | true | hibernate_second_level_cache |
| regular/regular_03.yaml | r_03 | cpu1_ram512mb_rep2_cache_off | 1 | 512 MB | 536870912 | 2 | false | none |
| regular/regular_04.yaml | r_04 | cpu1_ram1gb_rep1_cache_on | 1 | 1 GB | 1073741824 | 1 | true | hibernate_second_level_cache |
| regular/regular_05.yaml | r_05 | cpu1_ram1gb_rep1_cache_off | 1 | 1 GB | 1073741824 | 1 | false | none |
| regular/regular_06.yaml | r_06 | cpu1_ram1gb_rep2_cache_on | 1 | 1 GB | 1073741824 | 2 | true | hibernate_second_level_cache |
| regular/regular_07.yaml | r_07 | cpu1_ram1gb_rep2_cache_off | 1 | 1 GB | 1073741824 | 2 | false | none |
| regular/regular_08.yaml | r_08 | cpu1_ram2gb_rep1_cache_on | 1 | 2 GB | 2147483648 | 1 | true | hibernate_second_level_cache |
| regular/regular_09.yaml | r_09 | cpu1_ram2gb_rep1_cache_off | 1 | 2 GB | 2147483648 | 1 | false | none |
| regular/regular_10.yaml | r_10 | cpu1_ram2gb_rep2_cache_off | 1 | 2 GB | 2147483648 | 2 | false | none |
| regular/regular_11.yaml | r_11 | cpu2_ram512mb_rep1_cache_on | 2 | 512 MB | 536870912 | 1 | true | hibernate_second_level_cache |
| regular/regular_12.yaml | r_12 | cpu2_ram512mb_rep1_cache_off | 2 | 512 MB | 536870912 | 1 | false | none |
| regular/regular_13.yaml | r_13 | cpu2_ram512mb_rep2_cache_on | 2 | 512 MB | 536870912 | 2 | true | hibernate_second_level_cache |
| regular/regular_14.yaml | r_14 | cpu2_ram1gb_rep1_cache_off | 2 | 1 GB | 1073741824 | 1 | false | none |
| regular/regular_15.yaml | r_15 | cpu2_ram1gb_rep2_cache_on | 2 | 1 GB | 1073741824 | 2 | true | hibernate_second_level_cache |
| regular/regular_16.yaml | r_16 | cpu2_ram1gb_rep2_cache_off | 2 | 1 GB | 1073741824 | 2 | false | none |
| regular/regular_17.yaml | r_17 | cpu2_ram2gb_rep1_cache_on | 2 | 2 GB | 2147483648 | 1 | true | hibernate_second_level_cache |
| regular/regular_18.yaml | r_18 | cpu2_ram2gb_rep1_cache_off | 2 | 2 GB | 2147483648 | 1 | false | none |
| regular/regular_19.yaml | r_19 | cpu2_ram2gb_rep2_cache_on | 2 | 2 GB | 2147483648 | 2 | true | hibernate_second_level_cache |
| regular/regular_20.yaml | r_20 | cpu2_ram2gb_rep2_cache_off | 2 | 2 GB | 2147483648 | 2 | false | none |
| regular/regular_21.yaml | r_21 | cpu3_ram512mb_rep1_cache_on | 3 | 512 MB | 536870912 | 1 | true | hibernate_second_level_cache |
| regular/regular_22.yaml | r_22 | cpu3_ram512mb_rep1_cache_off | 3 | 512 MB | 536870912 | 1 | false | none |
| regular/regular_23.yaml | r_23 | cpu3_ram512mb_rep2_cache_on | 3 | 512 MB | 536870912 | 2 | true | hibernate_second_level_cache |
| regular/regular_24.yaml | r_24 | cpu3_ram512mb_rep2_cache_off | 3 | 512 MB | 536870912 | 2 | false | none |
| regular/regular_25.yaml | r_25 | cpu3_ram1gb_rep1_cache_on | 3 | 1 GB | 1073741824 | 1 | true | hibernate_second_level_cache |
| regular/regular_26.yaml | r_26 | cpu3_ram1gb_rep1_cache_off | 3 | 1 GB | 1073741824 | 1 | false | none |
| regular/regular_27.yaml | r_27 | cpu3_ram1gb_rep2_cache_off | 3 | 1 GB | 1073741824 | 2 | false | none |
| regular/regular_28.yaml | r_28 | cpu3_ram2gb_rep1_cache_on | 3 | 2 GB | 2147483648 | 1 | true | hibernate_second_level_cache |
| regular/regular_29.yaml | r_29 | cpu3_ram2gb_rep2_cache_on | 3 | 2 GB | 2147483648 | 2 | true | hibernate_second_level_cache |
| regular/regular_30.yaml | r_30 | cpu3_ram2gb_rep2_cache_off | 3 | 2 GB | 2147483648 | 2 | false | none |

### Summary

- Total scenarios: 30
- CPU cores:
  - 1: 10
  - 2: 10
  - 3: 10
- Memory:
  - 512 MB: 10
  - 1 GB: 10
  - 2 GB: 10
- Replicas:
  - 1: 15
  - 2: 15
- Cache enabled:
  - true: 15
  - false: 15

## Generalization

| File | ID | Name | CPU cores | Memory | Memory bytes | Replicas | Cache enabled | Cache implementation |
|---|---|---|---:|---|---:|---:|---|---|
| generalization/generalization_01.yaml | g_01 | cpu1_ram512mb_rep1_cache_off | 1 | 512 MB | 536870912 | 1 | false | none |
| generalization/generalization_02.yaml | g_02 | cpu1_ram2gb_rep2_cache_on | 1 | 2 GB | 2147483648 | 2 | true | hibernate_second_level_cache |
| generalization/generalization_03.yaml | g_03 | cpu2_ram1gb_rep1_cache_on | 2 | 1 GB | 1073741824 | 1 | true | hibernate_second_level_cache |
| generalization/generalization_04.yaml | g_04 | cpu2_ram512mb_rep2_cache_off | 2 | 512 MB | 536870912 | 2 | false | none |
| generalization/generalization_05.yaml | g_05 | cpu3_ram2gb_rep1_cache_off | 3 | 2 GB | 2147483648 | 1 | false | none |
| generalization/generalization_06.yaml | g_06 | cpu3_ram1gb_rep2_cache_on | 3 | 1 GB | 1073741824 | 2 | true | hibernate_second_level_cache |

### Summary

- Total scenarios: 6
- CPU cores:
  - 1: 2
  - 2: 2
  - 3: 2
- Memory:
  - 512 MB: 2
  - 1 GB: 2
  - 2 GB: 2
- Replicas:
  - 1: 3
  - 2: 3
- Cache enabled:
  - true: 3
  - false: 3

## Extrapolation

| File | ID | Name                       | CPU cores | Memory | Memory bytes | Replicas | Cache enabled | Cache implementation |
|---|---|----------------------------|----------:|---|---:|---:|---|---|
| extrapolation/extrapolation_01.yaml | e_01 | cpu4_ram1gb_rep1_cache_off |         4 | 1 GB | 1073741824 | 1 | false | none |
| extrapolation/extrapolation_02.yaml | e_02 | cpu2_ram3gb_rep2_cache_on  |         2 | 3 GB | 3221225472 | 2 | true | hibernate_second_level_cache |
| extrapolation/extrapolation_03.yaml | e_03 | cpu3_ram2gb_rep3_cache_off |         3 | 2 GB | 2147483648 | 3 | false | none |
| extrapolation/extrapolation_04.yaml | e_04 | cpu4_ram3gb_rep3_cache_on  |         4 | 3 GB | 3221225472 | 3 | true | hibernate_second_level_cache |

### Summary

- Total scenarios: 4
- CPU cores:
  - 2: 1
  - 3: 1
  - 4: 2
- Memory:
  - 1 GB: 1
  - 2 GB: 1
  - 3 GB: 2
- Replicas:
  - 1: 1
  - 2: 1
  - 3: 2
- Cache enabled:
  - true: 2
  - false: 2

