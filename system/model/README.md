# Regional Rainfall Classifier

This directory holds the epoch-14 checkpoint selected by validation accuracy from `area_refine_group_seed0`.

| File | Contents |
| --- | --- |
| `best_accuracy.pt` | VGG16 with cumulative-area MLP fusion, refined using cross-entropy and grouped loss. The checkpoint format is `area_warning_refine_v1` with mode `fusion`. |
| `vgg_area_fusion.py` | Model architecture and cumulative-area feature calculation. |
| `experiment.json` | Original training and refinement configuration. |
| `metrics_best_accuracy_val.json`, `metrics_best_accuracy_test.json` | Original validation and test metrics. |
| `warning_selection.json` | Evaluation against the warning-specific constraints. No checkpoint met all of those constraints in this run. |
| `manifest.json` | Training source, SHA-256, model input layout, and class order. |

The CNN input is a 40 × 40 tile with grayscale channels ordered as R = t−2, G = t−1, and B = t. The training transform resizes the CNN input to 224 × 224. The MLP uses five cumulative area ratios from the current 40 × 40 grayscale tile, with thresholds of 52, 86, 119, 153, and 187 and a denominator of 1,600 pixels.

For archived observations, the service supplies three radar frames. For a single upload, it repeats the frame across the three channels. Echo values outside the selected city are set to zero. City-level report statistics use the valid city area as their denominator.
