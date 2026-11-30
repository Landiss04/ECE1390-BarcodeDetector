# Tuning notes

- tune split only (n=100), shape based selection, sobel fixed at 3
- coordinate-wise search, at most 2 passes, 136 trials
- rule: more hits, or same hits and mean IoU gain >= 0.005; ties between candidates go to the best neighbour average
- headline method (from tune only): **gxgy**

## Values tried

- window: [11, 15, 21, 27, 31]
- close_ksize: [(11, 11), (15, 15), (21, 21), (27, 27), (31, 31), (21, 7), (31, 11)]
- open_ksize: [(3, 3), (5, 5), (7, 7), (11, 11), (15, 15)]
- blur_ksize: [3, 5, 7, 9]
- min_area_frac: [0.005, 0.01, 0.02, 0.04]
- min_rect: [0.4, 0.5, 0.6, 0.7]
- aspect_range: [(1.0, 4.0), (1.0, 6.0), (1.0, 8.0), (1.0, 10.0), (1.2, 6.0)]

## gxgy

- before: 99/100 hits, mean IoU 0.862
- after: 99/100 hits, mean IoU 0.867
- chosen: {'blur_ksize': 5, 'sobel_ksize': 3, 'window': 31, 'close_ksize': (21, 21), 'open_ksize': (7, 7), 'min_area_frac': 0.01, 'min_rect': 0.5, 'aspect_range': (1.0, 6.0)}

## tensor

- before: 89/100 hits, mean IoU 0.763
- after: 93/100 hits, mean IoU 0.792
- chosen: {'blur_ksize': 5, 'sobel_ksize': 3, 'window': 27, 'close_ksize': (31, 11), 'open_ksize': (7, 7), 'min_area_frac': 0.01, 'min_rect': 0.5, 'aspect_range': (1.0, 6.0)}
