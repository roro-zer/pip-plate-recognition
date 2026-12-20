| model | CV acc | CV macro-F1 | Null FA | unseen theme acc | 10% data acc | params | latency ms (CPU) |
|---|---|---|---|---|---|---|---|
| cs_attnnet | 98.0 ± 1.4 (5) | 98.1 ± 1.3 | 0.0 ± 0.0 | nan ± nan (0) | nan ± nan (0) | 2.19 M | 21 |
| cs_attnnet_noA | 18.1 ± 0.5 (5) | 13.1 ± 1.7 | 4.7 ± 1.7 | nan ± nan (0) | nan ± nan (0) | 2.19 M | 26 |
| cs_attnnet_noB | 96.3 ± 2.9 (5) | 96.4 ± 2.9 | 0.0 ± 0.0 | nan ± nan (0) | nan ± nan (0) | 2.19 M | 24 |
| resnet50 | 96.3 ± 2.4 (5) | 96.4 ± 2.2 | 0.0 ± 0.0 | nan ± nan (0) | nan ± nan (0) | 23.58 M | 25 |
| vit_b16 | 99.1 ± 1.0 (5) | 99.2 ± 0.9 | 0.0 ± 0.0 | nan ± nan (0) | nan ± nan (0) | 85.71 M | 44 |

| model | clean | illuminant | noise | jpeg | downsample |
|---|---|---|---|---|---|
| cs_attnnet | 98.0 | -10.0 ± 2.5 | +0.0 ± 0.6 | -0.6 ± 1.2 | +0.0 ± 0.0 |
| cs_attnnet_noA | 12.4 | -0.8 ± 4.3 | -1.4 ± 2.3 | -1.0 ± 5.9 | -1.2 ± 4.4 |
| cs_attnnet_noB | 96.2 | -11.6 ± 3.5 | -0.2 ± 0.4 | -3.8 ± 2.5 | +0.2 ± 0.4 |
| resnet50 | 97.0 | -24.2 ± 5.6 | +1.2 ± 0.7 | +2.2 ± 1.6 | +2.2 ± 1.3 |
| vit_b16 | 99.4 | -0.8 ± 1.0 | +0.0 ± 0.0 | -0.4 ± 0.8 | +0.0 ± 0.0 |
