# Follow-up results on test

**Added after the official test results had been seen.** Settings were chosen on
the development set only. The official result stays `gxgy (official)`.

Each cell: hits = detection rate / mean IoU.

| images | gxgy (official) | tensor (official) | coherence fix | rotate and retry |
|---|---|---|---|---|
| test photos (all) | 244/259 = 94.2% / 0.838 | 232/259 = 89.6% / 0.777 | 232/259 = 89.6% / 0.798 | 255/259 = 98.5% / 0.875 |
| tilt 0-15 deg | 197/200 = 98.5% / 0.871 | 176/200 = 88.0% / 0.757 | 177/200 = 88.5% / 0.780 | 197/200 = 98.5% / 0.870 |
| tilt 15-45 deg | 47/52 = 90.4% / 0.823 | 49/52 = 94.2% / 0.841 | 48/52 = 92.3% / 0.852 | 51/52 = 98.1% / 0.889 |
| tilt 45-90 deg | 0/7 = 0.0% / 0.000 | 7/7 = 100.0% / 0.871 | 7/7 = 100.0% / 0.904 | 7/7 = 100.0% / 0.908 |
| rotated copies (artificial) | 260/777 = 33.5% / 0.286 | 680/777 = 87.5% / 0.765 | 692/777 = 89.1% / 0.788 | 766/777 = 98.6% / 0.877 |

## Changes against the official gxgy (test photos)

| method | misses fixed | hits lost |
|---|---|---|
| tensor (official) | 11 | 23 |
| coherence fix | 11 | 23 |
| rotate and retry | 11 | 0 |

## Remaining rotate-and-retry misses

- 05102009082: IoU 0.31, tilt 26.4
- IMAG0406: IoU 0.00, tilt 1.1
- IMAG0419: IoU 0.00, tilt 2.3
- IMAG0488: IoU 0.00, tilt 2.5
