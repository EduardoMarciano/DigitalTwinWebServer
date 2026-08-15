# Metadata Scenarios Summary

## Regular

| File | ID | Name | CPU cores | Memory | Memory bytes | Replicas | Cache enabled | Cache implementation |
|---|---|---|---:|---|---:|---:|---|---|
| regular/regular_01.yaml | r_01 | cpu0_5_ram512mb_rep1_cache_on | 0.5 | 512 MB | 536870912 | 1 | true | hibernate_second_level_cache |
| regular/regular_02.yaml | r_02 | cpu0_5_ram512mb_rep2_cache_on | 0.5 | 512 MB | 536870912 | 2 | true | hibernate_second_level_cache |
| regular/regular_03.yaml | r_03 | cpu0_5_ram512mb_rep2_cache_off | 0.5 | 512 MB | 536870912 | 2 | false | none |
| regular/regular_04.yaml | r_04 | cpu0_5_ram1024mb_rep1_cache_on | 0.5 | 1024 MB | 1073741824 | 1 | true | hibernate_second_level_cache |
| regular/regular_05.yaml | r_05 | cpu0_5_ram1024mb_rep1_cache_off | 0.5 | 1024 MB | 1073741824 | 1 | false | none |
| regular/regular_06.yaml | r_06 | cpu0_5_ram1024mb_rep2_cache_on | 0.5 | 1024 MB | 1073741824 | 2 | true | hibernate_second_level_cache |
| regular/regular_07.yaml | r_07 | cpu0_5_ram1024mb_rep2_cache_off | 0.5 | 1024 MB | 1073741824 | 2 | false | none |
| regular/regular_08.yaml | r_08 | cpu0_5_ram1536mb_rep1_cache_on | 0.5 | 1536 MB | 1610612736 | 1 | true | hibernate_second_level_cache |
| regular/regular_09.yaml | r_09 | cpu0_5_ram1536mb_rep1_cache_off | 0.5 | 1536 MB | 1610612736 | 1 | false | none |
| regular/regular_10.yaml | r_10 | cpu0_5_ram1536mb_rep2_cache_off | 0.5 | 1536 MB | 1610612736 | 2 | false | none |
| regular/regular_11.yaml | r_11 | cpu1_ram512mb_rep1_cache_on | 1 | 512 MB | 536870912 | 1 | true | hibernate_second_level_cache |
| regular/regular_12.yaml | r_12 | cpu1_ram512mb_rep1_cache_off | 1 | 512 MB | 536870912 | 1 | false | none |
| regular/regular_13.yaml | r_13 | cpu1_ram512mb_rep2_cache_on | 1 | 512 MB | 536870912 | 2 | true | hibernate_second_level_cache |
| regular/regular_14.yaml | r_14 | cpu1_ram1024mb_rep1_cache_off | 1 | 1024 MB | 1073741824 | 1 | false | none |
| regular/regular_15.yaml | r_15 | cpu1_ram1024mb_rep2_cache_on | 1 | 1024 MB | 1073741824 | 2 | true | hibernate_second_level_cache |
| regular/regular_16.yaml | r_16 | cpu1_ram1024mb_rep2_cache_off | 1 | 1024 MB | 1073741824 | 2 | false | none |
| regular/regular_17.yaml | r_17 | cpu1_ram1536mb_rep1_cache_on | 1 | 1536 MB | 1610612736 | 1 | true | hibernate_second_level_cache |
| regular/regular_18.yaml | r_18 | cpu1_ram1536mb_rep1_cache_off | 1 | 1536 MB | 1610612736 | 1 | false | none |
| regular/regular_19.yaml | r_19 | cpu1_ram1536mb_rep2_cache_on | 1 | 1536 MB | 1610612736 | 2 | true | hibernate_second_level_cache |
| regular/regular_20.yaml | r_20 | cpu1_ram1536mb_rep2_cache_off | 1 | 1536 MB | 1610612736 | 2 | false | none |
| regular/regular_21.yaml | r_21 | cpu1_5_ram512mb_rep1_cache_on | 1.5 | 512 MB | 536870912 | 1 | true | hibernate_second_level_cache |
| regular/regular_22.yaml | r_22 | cpu1_5_ram512mb_rep1_cache_off | 1.5 | 512 MB | 536870912 | 1 | false | none |
| regular/regular_23.yaml | r_23 | cpu1_5_ram512mb_rep2_cache_on | 1.5 | 512 MB | 536870912 | 2 | true | hibernate_second_level_cache |
| regular/regular_24.yaml | r_24 | cpu1_5_ram512mb_rep2_cache_off | 1.5 | 512 MB | 536870912 | 2 | false | none |
| regular/regular_25.yaml | r_25 | cpu1_5_ram1024mb_rep1_cache_on | 1.5 | 1024 MB | 1073741824 | 1 | true | hibernate_second_level_cache |
| regular/regular_26.yaml | r_26 | cpu1_5_ram1024mb_rep1_cache_off | 1.5 | 1024 MB | 1073741824 | 1 | false | none |
| regular/regular_27.yaml | r_27 | cpu1_5_ram1024mb_rep2_cache_off | 1.5 | 1024 MB | 1073741824 | 2 | false | none |
| regular/regular_28.yaml | r_28 | cpu1_5_ram1536mb_rep1_cache_on | 1.5 | 1536 MB | 1610612736 | 1 | true | hibernate_second_level_cache |
| regular/regular_29.yaml | r_29 | cpu1_5_ram1536mb_rep2_cache_on | 1.5 | 1536 MB | 1610612736 | 2 | true | hibernate_second_level_cache |
| regular/regular_30.yaml | r_30 | cpu1_5_ram1536mb_rep2_cache_off | 1.5 | 1536 MB | 1610612736 | 2 | false | none |

### Summary

- Total scenarios: 30
- CPU cores:
  - 0.5: 10
  - 1: 10
  - 1.5: 10
- Memory:
  - 512 MB: 10
  - 1024 MB: 10
  - 1536 MB: 10
- Replicas:
  - 1: 15
  - 2: 15
- Cache enabled:
  - true: 15
  - false: 15

## Generalization

| File | ID | Name | CPU cores | Memory | Memory bytes | Replicas | Cache enabled | Cache implementation |
|---|---|---|---:|---|---:|---:|---|---|
| generalization/generalization_01.yaml | g_01 | cpu0_5_ram512mb_rep1_cache_off | 0.5 | 512 MB | 536870912 | 1 | false | none |
| generalization/generalization_02.yaml | g_02 | cpu0_5_ram1536mb_rep2_cache_on | 0.5 | 1536 MB | 1610612736 | 2 | true | hibernate_second_level_cache |
| generalization/generalization_03.yaml | g_03 | cpu1_ram1024mb_rep1_cache_on | 1 | 1024 MB | 1073741824 | 1 | true | hibernate_second_level_cache |
| generalization/generalization_04.yaml | g_04 | cpu1_ram512mb_rep2_cache_off | 1 | 512 MB | 536870912 | 2 | false | none |
| generalization/generalization_05.yaml | g_05 | cpu1_5_ram1536mb_rep1_cache_off | 1.5 | 1536 MB | 1610612736 | 1 | false | none |
| generalization/generalization_06.yaml | g_06 | cpu1_5_ram1024mb_rep2_cache_on | 1.5 | 1024 MB | 1073741824 | 2 | true | hibernate_second_level_cache |

### Summary

- Total scenarios: 6
- CPU cores:
  - 0.5: 2
  - 1: 2
  - 1.5: 2
- Memory:
  - 512 MB: 2
  - 1024 MB: 2
  - 1536 MB: 2
- Replicas:
  - 1: 3
  - 2: 3
- Cache enabled:
  - true: 3
  - false: 3

## Extrapolation

| File | ID | Name                       | CPU cores | Memory | Memory bytes | Replicas | Cache enabled | Cache implementation |
|---|---|----------------------------|----------:|---|---:|---:|---|---|
| extrapolation/extrapolation_01.yaml | e_01 | cpu2_ram1024mb_rep1_cache_off |         2 | 1024 MB | 1073741824 | 1 | false | none |
| extrapolation/extrapolation_02.yaml | e_02 | cpu1_ram2048mb_rep2_cache_on  |         1 | 2048 MB | 2147483648 | 2 | true | hibernate_second_level_cache |
| extrapolation/extrapolation_03.yaml | e_03 | cpu1_5_ram1536mb_rep3_cache_off |         1.5 | 1536 MB | 1610612736 | 3 | false | none |
| extrapolation/extrapolation_04.yaml | e_04 | cpu2_ram2048mb_rep3_cache_on  |         2 | 2048 MB | 2147483648 | 3 | true | hibernate_second_level_cache |

### Summary

- Total scenarios: 4
- CPU cores:
  - 1: 1
  - 1.5: 1
  - 2: 2
- Memory:
  - 1024 MB: 1
  - 1536 MB: 1
  - 2048 MB: 2
- Replicas:
  - 1: 1
  - 2: 1
  - 3: 2
- Cache enabled:
  - true: 2
  - false: 2
