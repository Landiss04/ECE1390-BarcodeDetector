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

# Follow-up (added after the official test results had been seen)

Tables: `results/followup_summary.md`. Development trials: `results/followup_dev_log.csv`.

- Rotate and retry: 255/259 = 98.5%, mean IoU 0.875. Fixes 11 official misses, loses 0.
- Tilt above 45 deg: 0/7 -> 7/7. On artificial rotated copies: 33.5% -> 98.6%.
- Picking between angles by stripe count beat picking by score strength on the dev set
  (400/400 against 396/400).
- The 4 remaining misses: 1 shifted label (`05102009082`), 3 upright `IMAG` photos where a
  long bright edge wins at every angle.
- Coherence used as a ratio (counted on the top 5% of energy): 232/259, the same hit count
  as the official tensor; mean IoU 0.777 -> 0.798. So the product of coherence and energy
  is not the main reason the tensor trails Gx-Gy.
- Bias to state: these ideas were motivated by failures we had already seen on test.


# Team answers (for the report)

- Test numbers were printed during development before the --final flag existed, but the team
  confirmed none were used to make design choices.
- The proposal said 155 images; that was a mistake. The project always used the same
  365-image dataset (1d_barcode_extended_plain).
- README steps verified on a fresh clone with Python 3.11.9 and requirements.txt:
  results match the committed ones.
