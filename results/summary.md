# Results

Each cell is detection rate (IoU >= 0.5) / mean IoU.
Headline method: `gxgy_shape`. Baseline: `baseline_light`.
`*_nopad` is a secondary result that ignores black padding.

## All methods, frozen settings

| method | tune (n=100) | test (n=259) |
|---|---|---|
| baseline_dark | 0.0% / 0.016 | 0.0% / 0.020 |
| baseline_light | 0.0% / 0.135 | 0.8% / 0.150 |
| gxgy | 99.0% / 0.862 | 93.4% / 0.829 |
| tensor | 84.0% / 0.725 | 86.5% / 0.749 |
| gxgy_morph | 99.0% / 0.867 | 94.2% / 0.837 |
| tensor_morph | 86.0% / 0.737 | 87.3% / 0.757 |
| gxgy_open_only | 98.0% / 0.853 | 93.4% / 0.828 |
| tensor_open_only | 84.0% / 0.722 | 86.5% / 0.746 |
| gxgy_shape | 99.0% / 0.867 | 94.2% / 0.838 |
| tensor_shape | 93.0% / 0.792 | 89.6% / 0.777 |
| gxgy_shape_nopad | 99.0% / 0.867 | 96.1% / 0.853 |
| tensor_shape_nopad | 96.0% / 0.817 | 94.6% / 0.822 |

## 95% confidence intervals on test (Wilson)

| method | hits | interval |
|---|---|---|
| gxgy_shape | 244/259 | 90.7% to 96.5% |
| gxgy_shape_nopad | 249/259 | 93.0% to 97.9% |
| tensor_shape | 232/259 | 85.3% to 92.7% |
| tensor_shape_nopad | 245/259 | 91.1% to 96.8% |

## Before and after tuning

| method | settings | tune | test | detection gap |
|---|---|---|---|---|
| gxgy_shape | defaults | 99.0% / 0.862 | 94.2% / 0.837 | 4.8 pts |
| gxgy_shape | tuned | 99.0% / 0.867 | 94.2% / 0.838 | 4.8 pts |
| tensor_shape | defaults | 89.0% / 0.763 | 87.6% / 0.759 | 1.4 pts |
| tensor_shape | tuned | 93.0% / 0.792 | 89.6% / 0.777 | 3.4 pts |

## Paired changes on test

| change | misses fixed | hits lost |
|---|---|---|
| gxgy_shape: defaults -> tuned | 2 | 2 |
| gxgy_shape: tuned -> nopad | 5 | 0 |
| tensor_shape: defaults -> tuned | 5 | 0 |
| tensor_shape: tuned -> nopad | 13 | 0 |

## Test results by photo group

| group | n | gxgy_shape | tensor_shape |
|---|---|---|---|
| numeric | 102 | 95.1% / 0.859 | 97.1% / 0.883 |
| IMAG | 96 | 90.6% / 0.792 | 75.0% / 0.632 |
| PICT | 61 | 98.4% / 0.874 | 100.0% / 0.827 |

## Test results by tilt

| tilt | n | gxgy_shape | tensor_shape |
|---|---|---|---|
| 0-15 deg | 200 | 98.5% / 0.871 | 88.0% / 0.757 |
| 15-45 deg | 52 | 90.4% / 0.823 | 94.2% / 0.841 |
| 45-90 deg | 7 | 0.0% / 0.000 | 100.0% / 0.871 |

## Headline misses on test (15)

| image | IoU | tilt (deg) |
|---|---|---|
| 05102009115 | 0.00 | 54.0 |
| 05102009228 | 0.00 | 88.4 |
| 05102009229 | 0.00 | 82.5 |
| IMAG0401 | 0.00 | 63.3 |
| IMAG0406 | 0.00 | 1.1 |
| IMAG0417 | 0.00 | 52.6 |
| IMAG0419 | 0.00 | 2.3 |
| IMAG0483 | 0.00 | 53.4 |
| IMAG0488 | 0.00 | 2.5 |
| IMAG0529 | 0.00 | 40.5 |
| PICT0036 | 0.00 | 57.5 |
| 05102009123 | 0.01 | 44.9 |
| 05102009082 | 0.31 | 26.4 |
| IMAG0388 | 0.31 | 38.0 |
| IMAG0482 | 0.41 | 38.1 |
