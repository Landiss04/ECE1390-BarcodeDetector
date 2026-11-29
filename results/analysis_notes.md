# Analysis notes (tune split only, n = 100, frozen parameters)

Reproduce with `python utils/analyze_misses.py` and `python utils/angle_figure.py`.

## Misses with shape selection
- Gx-Gy: 1 miss. `IMAG0408`: picked a long box edge on a tilted (52.5 deg), dark, glary photo.
- Tensor: 7 misses: 4 wrong object, 1 too large, 2 partial cover.
- In no miss did a correct blob exist and get passed over: the error happens before selection.
- No misaligned ground truth seen in the tune misses.

## Tensor misses, read by eye from the montage
- Black padding edge picked as the barcode (4): `IMAG0410`, `IMAG0423`, `IMAG0437`, `IMAG0467`.
- Barcode merged with padding / box edge strips (1): `IMAG0452`.
- Partial cover (2): `IMAG0468` (glare), `IMAG0533` (cause unclear).

## Black padding
- Solid black bars on the edges appear in all 148 non-excluded `IMAG` photos and in none of the others.
- Experiment only (not in the pipeline), zeroing scores near the padding:
  tensor 93 -> 96 hits, mean IoU 0.792 -> 0.817. Gx-Gy unchanged (99, 0.867).

## "The tensor ignores direction"
- Test: remove areas where horizontal edges dominate from the tensor score.
- Net effect: 93 -> 94 hits. Fixes `IMAG0410`, `IMAG0452`; breaks the tilted `IMAG0408`.
- Conclusion: partly supported. It explains some misses, not most. The gain is one image, within noise.

## Rotate-and-retry: skipped
| tilt (deg) | n | Gx-Gy + shape | tensor + shape |
|---|---|---|---|
| 0-15 | 81 | 100.0% | 91.4% |
| 15-30 | 16 | 100.0% | 100.0% |
| 30-45 | 2 | 100.0% | 100.0% |
| 45-60 | 1 | 0.0% | 100.0% |
| 60-90 | 0 | - | - |

- Gx-Gy shows no loss up to 45 deg on tune (18/18 from 15 to 45 deg).
- Above 45 deg there is only 1 tune image (missed). That cannot justify or rule out the step.
- This is a limitation of the data, not evidence that large tilt works.

## Other dataset facts
- 2 of the 359 masks have more than one region (`05102009195`, `IMAG0393`). We predict one blob.

# Final test run (added after the settings were frozen; nothing was changed afterwards)

Tables: `results/summary.md`. Montages: `results/misses_*_test.png`.

## Headline (Gx-Gy + shape): 244/259 = 94.2%, mean IoU 0.838
- Tilt is the main failure: 0 of 7 hits above 45 deg. The tensor gets 7 of 7.
- The rotate-and-retry decision rested on 1 high-tilt tune image. In hindsight the problem is real.
  The random split put 1 of the 8 high-tilt images in tune and 7 in test.
- 15 misses: 12 wrong object, 1 partial cover, 2 shifted overlap.
- Wrong objects seen by eye: box edges, window frames and other long sharp edges.
- `05102009082`: ground truth mask is visibly shifted off the barcode. Kept in the numbers.

## Padding variant (secondary)
- Gx-Gy 94.2% -> 96.1% (5 fixed, 0 lost). Tensor 89.6% -> 94.6% (13 fixed, 0 lost).
- The padding cost on test is larger than tune suggested for Gx-Gy (no change on tune).

## Tuning
- Gx-Gy: 2 test images fixed, 2 lost. Tuning made no real difference.
- Detection gap tune - test is 4.8 points before and after, so no sign that tuning overfit.

## Data limitation: tune and test share products
- `python utils/check_duplicates.py`: 314 of 359 barcodes decoded, only 49 distinct numbers.
- 194 of 227 decoded test images show a number that also appears in tune.
- The test images are new photos, but mostly not new products. Results likely look better
  than they would on unseen products (not measured).
