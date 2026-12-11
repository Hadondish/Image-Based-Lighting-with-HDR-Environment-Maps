# Image-Based-Lighting-with-HDR-Environment-Maps


# Image-Based Lighting with HDR Environment Maps

CS 116A Final Project (Project G) - Kevin Tran


A Porsche 911 Turbo S (992) on wet asphalt in front of the Shanghai Bund at night, with a glass
ball that shows the car upside down and a chrome ball that reflects the city. There are no
lights in the scene: everything is lit by a high-dynamic-range (HDR) photograph of the
Shanghai Bund. A ray that misses every object returns the light of the photograph in its direction,
so mirrors and glass show the city and matte surfaces (asphalt, tires, paint) are lit by
the whole sky. The result is tone mapped (exposure, Reinhard, gamma) for display.

Built on my CS 116A ray tracer, in Rust (crates: `image`, `rayon`).

Hero Image

![1796962371992](image/README/1796962371992.png)


Video Link: https://www.loom.com/share/df3e62fc9e9b437a8f737f5bbe6fde5c



## How to Build and Run

Needs to use Rust (stable). The HDR map goes in `envmaps/env.hdr` and the car in `models/car.obj`
(see Assets). Git clone the repo. From the repository folder:

```
cargo test                                  # unit tests
cargo run --release -- hero 1 1024 1920     # the hero image -> hero.png
```

Every command takes the exposure in stops first (`1` = twice as bright, `-1` = half).

| Command                                                       | Writes                                           | What it shows                                                          |
| ------------------------------------------------------------- | ------------------------------------------------ | ---------------------------------------------------------------------- |
| `cargo run --release -- hero 1 1024 1920`                   | `hero.png`                                     | Hero image: exposure, samples per pixel, width (height = width x 9/16) |
| `cargo run --release --  hero 1 1024 1920 puddles`          | `hero_puddles.png`                             | The same with rain puddles that reflect the city                       |
| `cargo run --release --  hero 1 16 1280 uniform`            | `hero_uniform.png`                             | Without importance sampling (the "before" image)                       |
| `cargo run --release --  hero 1 256 1920 near` / `beside` | `hero_near.png`, `hero_beside.png`           | Other places for the glass ball                                        |
| `cargo run --release --  compare 1 64 1280`                 | `compare_pointlights.png`, `compare_ibl.png` | The same scene and camera lit by point lights vs. the HDR map          |
| `cargo run --release --  bench 1`                           | `bench.md`                                     | The measurement: noise and time with and without importance sampling   |
| `cargo run --release --  testmap`                           | `testmap_correct.png`, `bug_mirrored.png`    | Lookup check with a test map, and the mirrored-world bug               |
| `cargo run --release -- bvh 1 64`                           | `bvh_teapot.png`                               | BVH vs. linear search timing                                           |
| `cargo run --release -- envtest 1`                          | `envtest.png`                                  | Only the environment map                                               |
| `cargo run --release -- mirror 1`                           | `mirror.png`                                   | One chrome ball to check that reflections show the city                |
| `cargo run --release -- glass 1`                            | `glass.png`                                    | Adds a glass ball, checking for refraction and Fresnel.                |
| `cargo run --release -- diffuse 1 64`                       | `diffuse.png`                                  | Several balls on a matte floor.                                        |
|                                                               |                                                  |                                                                        |

All run as `cargo run --release -- COMMAND`. The words after the width (`puddles`,
`uniform`, `near`, `beside`) can be combined in any order. The earlier assignments still work and
run: `cargo run --release` (meshes and the vase scene) and `cargo run --release -- earth`
(texture mapping).

## Results

**Before / after (same camera, 16 samples per pixel):** plain random bounces (left) vs.
importance sampling of the map with MIS (right).


Before Uniform Scaling

![1796962413507](image/README/1796962413507.png)


After Uniform Scaling

![1796962426465](image/README/1796962426465.png)

**Point lights vs. image-based lighting (same scene and camera):** with two point lights and
Blinn-Phong (Whitted 1980) the balls can only reflect a flat sky and the shadows are hard;
lit by the map, they show the city and the shadows are soft.

| Point lights                                      | HDR environment map                               |
| ------------------------------------------------- | ------------------------------------------------- |
| ![1796962451503](image/README/1796962451503.png)  | ![1796962458187](image/README/1796962458187.png)  |

**Bug and fix:** copying the texture-mapping globe formula, `atan2(d.x, d.z)`, mirrors the
world, because the map is seen from the *inside* of the sphere. A test map with a known
color in each direction (red = right, +X) shows it: red on the left is the bug. The fix is
`atan2(d.x, -d.z)`; `EnvMap::mirrored` brings the bug back for this image.

| Bug: mirrored world                               | Fixed                                             |
| ------------------------------------------------- | ------------------------------------------------- |
| ![1796962485648](image/README/1796962485648.png)  | ![1796962494693](image/README/1796962494693.png)  |

## Measurement

Error = RMS difference from a 1024-spp reference rendered with a different random seed,
per pixel and color channel, after tone mapping (0..1). Hero view, 320 x 180 pixels,
Shanghai Bund 4K HDR, exposure +1 stop, Reinhard, release build, 10 CPU threads (rayon),
(MacBook Pro M1 Pro). From `cargo run --release -- bench 1`:

| Samples per pixel (spp) | uniform: error | uniform: time (s) | importance sampling: error | importance sampling: time (s) |
| ----------------------- | -------------- | ----------------- | -------------------------- | ----------------------------- |
| 4                       | 0.1719         | 0.03              | 0.0846                     | 0.06                          |
| 16                      | 0.1417         | 0.12              | 0.0496                     | 0.21                          |
| 64                      | 0.1142         | 0.43              | 0.0301                     | 0.84                          |

- **Importance sampling at 4 spp has lower error than uniform sampling at 64 spp
  (0.085 vs. 0.114), in about 7x less time.**
- Each importance-sampled path costs about 2x (an extra aimed ray and a shadow test), but
  at the same 64 spp its error is 3.8x lower.
- With importance sampling, 4x the samples roughly halves the error (0.085, 0.050, 0.030),
  as Monte Carlo error should (1/sqrt(spp)). Uniform sampling barely improves: the firefly
  clamp throws away most of the lamps' light, so it converges to a darker, wrong image.
  That part of its error is bias, not noise.

BVH (step 7, teapot, 6,320 triangles): Linear search 1.99s, BVH 0.08s, ~25x faster (256 x 192, 4 spp). The Porsche has 447,315 triangles in one mesh with one BVH (262,143 nodes,
built in about 0.5 s).

## How it works

1. **Lookup by direction** (`envmap.rs`): `u = atan2(d.x, -d.z) / 2PI + 0.5`,
   `v = acos(d.y) / PI`, bilinear filtering (u wraps around, v is clamped), the map rotated
   90 degrees so the skyline is behind the car.
2. **Miss = the light** (`ibl.rs`): a ray that escapes returns `environment(d)`. Mirrors
   follow the reflected ray; glass picks reflection or refraction by Schlick's Fresnel
   (Snell's law, total internal reflection); matte surfaces send a cosine-weighted random
   ray (path tracing).
3. **Importance sampling + MIS** (`envmap.rs`, `ibl.rs`): the map is turned into a
   probability table (luminance x sin(theta), row and column running totals). A diffuse hit
   also aims one ray at a direction picked from the table (two binary searches), with a
   shadow test. Each estimate is weighted by Veach's power heuristic
   `pdf_a^2 / (pdf_a^2 + pdf_b^2)`, so the two add up to the right answer.
4. **Tone mapping** (`tonemap.rs`): average in linear light first, then exposure
   (2^stops), Reinhard `c / (1 + c)`, gamma 1/2.2.
5. **The car** (`car_scene.rs`, `obj.rs`, `polymesh.rs`): one mesh with one BVH, a material
   per triangle chosen from the part's name: car paint (`Coated`: Fresnel between a
   clear-coat reflection and the diffuse paint), thin glass for windows, chrome, rubber.
6. **Ground** (`asphalt.rs`): procedural asphalt from layered value noise (wear, grain, stone
   chips, faint stains, worn parking lines). Puddles are where low-frequency noise is above
   a threshold; there the ground is water (a clear coat with ior 1.33 over darker asphalt).

Edge cases handled: total internal reflection (`refract` returns `None`, Fresnel = 1),
entering vs. leaving glass (`Hit::front_face`), `acos` of a value just above 1 (clamped),
the offset for new rays (`RAY_OFFSET`), and fireflies (clamp at 20 per light sample).

Checks: the white furnace test (a 0.5 albedo floor under a uniform sky of 1 must give
exactly 0.5), the map's pdf integrates to 1 over the sphere, MIS agrees with plain
sampling with lower variance, and the BVH finds exactly what brute force finds.

## File Legend

| File                                                                                                                                                            | What                                                                                                                                              | Lectures Used                                             |
| --------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------- |
| `src/envmap.rs`                                                                                                                                               | HDR loading, `environment(d)` lookup, bilinear filtering, rotation, test map, mirrored bug; importance sampling (`sample_direction`, `pdf`) | Image-Based Lighting, Texture Mapping                     |
| `src/ibl.rs`                                                                                                                                                  | `trace_ibl`: the path tracer (miss, mirror, glass, thin glass, car paint, diffuse with MIS)                                                     | Image-Based Lighting, Sampling, Reflection and Refraction |
| `src/tonemap.rs`                                                                                                                                              | exposure, Reinhard, clip, gamma                                                                                                                   | Image-Based Lighting                                      |
| `src/optics.rs`                                                                                                                                               | `reflect`, `refract` (Snell), `schlick` (Fresnel)                                                                                           | Reflection and Refraction                                 |
| `src/sampling.rs`                                                                                                                                             | random number generator, cosine-weighted directions                                                                                               | Sampling                                                  |
| `src/render.rs`                                                                                                                                               | `render_ibl`: jittered samples per pixel, rows in parallel (rayon)                                                                              | Sampling                                                  |
| `src/scene.rs`                                                                                                                                                | objects, closest hit, environment, `blocked` (shadow test for MIS)                                                                              | Ray Tracing                                               |
| `src/whitted.rs`                                                                                                                                              | the point-light renderer for the comparison                                                                                                       | Shading, Shadows, Reflection and Refraction               |
| `src/material.rs`                                                                                                                                             | surfaces (Diffuse, Mirror, Glass, ThinGlass, Coated), Blinn-Phong `shade_pixel`                                                                 | Shading                                                   |
| `src/polymesh.rs`                                                                                                                                             | triangle meshes, BVH, a material per triangle                                                                                                     | Meshes, BVH                                               |
| `src/obj.rs`                                                                                                                                                  | .obj reader with `usemtl` and `.mtl` colors                                                                                                   | Meshes                                                    |
| `src/asphalt.rs`                                                                                                                                              | procedural asphalt and puddles                                                                                                                    | Texture Mapping                                           |
| `src/car_scene.rs`                                                                                                                                            | the car, materials by part name, camera, `hero`, `compare`, `bench`                                                                         |                                                           |
| `src/main.rs`                                                                                                                                                 | the commands                                                                                                                                      |                                                           |
| `src/camera.rs`, `ray.rs`, `vec3.rs`, `mat4.rs`, `transform.rs`, `shape.rs`, `sphere.rs`, `plane.rs`, `texture.rs`, `light.rs`, `film.rs` | the base ray tracer from the course assignments                                                                                                   | Ray Tracing, Transformations                              |
| `tools/gltf_to_obj.py`                                                                                                                                        | converts the Sketchfab glTF to `car.obj` + `car.mtl`                                                                                          |                                                           |

## Assets

| Asset                                  | Source                                                                                                                                                                    | License                                                                                                                                              |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------- |
| `envmaps/env.hdr`                    | "Shanghai Bund" (4K, .hdr), Poly Haven, https://polyhaven.com/a/shanghai_bund                                                                                             | CC0                                                                                                                                                  |
| `models/car.obj`, `models/car.mtl` | converted from "2021 Porsche 911 Turbo S (992)" by Ddiaz Design, Sketchfab: https://sketchfab.com/3d-models/2021-porsche-911-turbo-s-992-b6756fc06654405a839bf14e931e4c83 | CC BY-NC-SA 4.0 (http://creativecommons.org/licenses/by-nc-sa/4.0/). The converted model is a modified version and is shared under the same license. |

To redo the car conversion from the original Sketchfab download:

```
pip3 install trimesh pillow numpy
python3 tools/gltf_to_obj.py path/to/scene.gltf models/car.obj
```

The converter applies the glTF transforms, averages each texture into one color, and puts
a category in front of every material name (`paint_`, `glass_`, `chrome_`, `tire_`,
`gloss_`, `matte_`) from the glTF's color, metallic, roughness and transparency values.

## References

1. P. Debevec, "Rendering synthetic objects into real scenes: bridging traditional and image-based graphics with global illumination and high dynamic range photography," *SIGGRAPH 1998*, pp. 189-198. https://doi.org/10.1145/280814.280864 (lighting synthetic objects with an HDR map; the miss case returns the map)
2. E. Veach and L. Guibas, "Optimally combining sampling techniques for Monte Carlo rendering," *SIGGRAPH 1995*, pp. 419-428. https://doi.org/10.1145/218380.218498 (multiple importance sampling and the power heuristic in `ibl.rs`)
3. E. Reinhard, M. Stark, P. Shirley and J. Ferwerda, "Photographic tone reproduction for digital images," *ACM Transactions on Graphics* 21(3), 2002, pp. 267-276. https://doi.org/10.1145/566654.566575 (the `c / (1 + c)` operator in `tonemap.rs`)
4. J. Kajiya, "The rendering equation," *SIGGRAPH 1986*, pp. 143-150. https://doi.org/10.1145/15886.15902 (path tracing)
5. T. Whitted, "An improved illumination model for shaded display," *Communications of the ACM* 23(6), 1980, pp. 343-349. https://doi.org/10.1145/358876.358882 (the point-light renderer in `whitted.rs`)
6. C. Schlick, "An inexpensive BRDF model for physically-based rendering," *Computer Graphics Forum* 13(3), 1994, pp. 233-246. https://doi.org/10.1111/1467-8659.1330233 (Fresnel in `optics.rs`)
7. T. Kay and J. Kajiya, "Ray tracing complex scenes," *SIGGRAPH 1986*, pp. 269-278. https://doi.org/10.1145/15886.15916 (bounding volume hierarchy (BVH)))
8. M. Pharr, W. Jakob and G. Humphreys, *Physically Based Rendering: From Theory to Implementation*, 4th ed., MIT Press, 2023, section 12.5 (image infinite lights) and chapter 7 (BVH). https://pbr-book.org

Other resources (not counted as references): CS 116A lecture slides, Poly Haven.

## Model credit

This work is based on "2021 Porsche 911 Turbo S (992)"
(https://sketchfab.com/3d-models/2021-porsche-911-turbo-s-992-b6756fc06654405a839bf14e931e4c83)
by Ddiaz Design (https://sketchfab.com/ddiaz-design), licensed under CC-BY-NC-SA-4.0
(http://creativecommons.org/licenses/by-nc-sa/4.0/).
