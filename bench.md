# Measurement: noise with and without importance sampling

Hero view, 320 x 180 pixels, Shanghai Bund 4K HDR, exposure +1 stops, Reinhard, 10 CPU threads (rayon), release build.
Error = RMS difference from a 1024-spp reference (other random seed), per pixel and channel, after tone mapping (0..1).

| spp | uniform: error | uniform: time (s) | importance sampling: error | importance sampling: time (s) |
|---|---|---|---|---|
| 4 | 0.1719 | 0.03 | 0.0846 | 0.06 |
| 16 | 0.1417 | 0.12 | 0.0496 | 0.21 |
| 64 | 0.1142 | 0.43 | 0.0301 | 0.84 |

Each 4x more samples should roughly halve the error (Monte Carlo error falls as 1/sqrt(spp)).
Uniform sampling also loses light to the firefly clamp, so its error stops falling: that part is bias, not noise.
