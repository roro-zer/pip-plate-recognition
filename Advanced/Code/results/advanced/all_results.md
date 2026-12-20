| model | CV acc | CV macro-F1 | Null FA | unseen theme acc | 10% data acc | params | latency ms (CPU) |
|---|---|---|---|---|---|---|---|
| cs_attnnet | 98.0 ± 1.4 (5) | 98.1 ± 1.3 | 0.0 ± 0.0 | nan ± nan (0) | nan ± nan (0) | 2.19 M | 21 |
| cs_attnnet_noA | 17.7 ± 0.4 (3) | 12.3 ± 1.5 | 4.3 ± 1.5 | nan ± nan (0) | nan ± nan (0) | 2.19 M | 26 |

| model | clean | illuminant | noise | jpeg | downsample |
|---|---|---|---|---|---|
| cs_attnnet | 98.0 | -10.0 ± 2.5 | +0.0 ± 0.6 | -0.6 ± 1.2 | +0.0 ± 0.0 |
| cs_attnnet_noA | 11.0 | +1.0 ± 3.7 | -0.0 ± 1.6 | +0.7 ± 4.7 | -0.3 ± 4.2 |
