<div align="center">

# CUDA Path Tracer

### An independent CUDA / C++ graphics-systems project by charlesAcmen

[简体中文](README.md) · **English**

<img src="https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17" />
<img src="https://img.shields.io/badge/CUDA-Parallel%20Rendering-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA" />
<img src="https://img.shields.io/badge/OpenGL-CUDA%20Interop-5586A4?style=for-the-badge&logo=opengl&logoColor=white" alt="OpenGL" />
<img src="https://img.shields.io/badge/glTF-2.0-FFCA28?style=for-the-badge&logo=khronosgroup&logoColor=black" alt="glTF 2.0" />
<img src="https://img.shields.io/badge/Windows-Visual%20Studio%202022-0078D4?style=for-the-badge&logo=windows&logoColor=white" alt="Windows" />
<img src="https://img.shields.io/badge/CMake-3.24%2B-064F8C?style=for-the-badge&logo=cmake&logoColor=white" alt="CMake" />
<img src="https://img.shields.io/badge/Renderer-Wavefront%20Path%20Tracing-8A2BE2?style=for-the-badge" alt="Wavefront path tracing" />

</div>

> A living, independently maintained CUDA wavefront path tracer for GPU rendering, asset-pipeline, and graphics-systems work. This repository is **not** an assignment submission.

## Showcase

<p align="center">
  <img src="1.jpg" width="31%" alt="GTA-inspired material showcase poster" />
  <img src="2.jpg" width="31%" alt="Vice City-inspired scene showcase poster" />
  <img src="3.jpg" width="31%" alt="Reflective and refractive material showcase poster" />
</p>

<p align="center"><em>Three poster studies assembled from renderer output: material, asset-loading, and scene-composition experiments.</em></p>

<p align="center">
  <img src="history/rockstar_gallery.png.2026-09-01_06-12-43z.5000samp.png" width="78%" alt="Archived CUDA Path Tracer gallery render" />
</p>

<p align="center"><em>An archived path-traced gallery scene from development.</em></p>

`history/` preserves selected real development renders rather than replacing process evidence with synthetic marketing imagery. Third-party characters, logos, and source assets remain the property of their respective owners and appear only where used for renderer testing or showcase work.

## Run on Windows

### Prerequisites

- NVIDIA GPU and a CUDA Toolkit supported by your compiler
- CMake 3.24+, a C++17 compiler, and an OpenGL-capable display
- Visual Studio 2022 with CUDA Visual Studio Integration installed

The repository already vendors its Windows-side GLFW, GLEW, and GLM dependencies.

```powershell
cmake -B build
cmake --build build --config Release
build\bin\Release\cis565_path_tracer.exe scenes\cornell_box.json
```

Start with `scenes/cornell_box.json`. A successful run opens the progressive renderer and writes the final PNG to `outputs/<scene-name>/<UTC-run-id>/`.

| Input | Action |
|---|---|
| `W` `A` `S` `D`, `Space`, `Left Shift` | Free-fly movement |
| Left drag / right drag / wheel / middle drag | Rotate / dolly / pan |
| `R` | Restore the scene camera |
| `P` | Save the current display image |
| `Esc` | Save and exit |

## Import your glTF or GLB

Mesh paths are resolved **relative to the scene JSON**. Put downloaded models below `scenes/Models/`: new files there are intentionally ignored, preventing accidental uploads of large texture sets and model caches. Existing tracked assets and scene JSON files are preserved.

1. Download a model, for example from [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets), and retain its licence and attribution information.
2. Copy the **whole** model folder into `scenes/Models/<ModelName>/`.
   - A `.gltf` needs its referenced `.bin` and image files alongside it.
   - A `.glb` is normally self-contained.
3. Copy a scene template such as `scenes/boombox.json` and edit its asset entry. Scene JSON is versioned separately; downloaded model files are not.

```json
{
  "FILE": "Models/MyModel/glTF/MyModel.gltf",
  "MATERIAL": "my_pbr_material",
  "TRANS": [0, 1, 0],
  "ROTAT": [0, 180, 0],
  "SCALE": [1, 1, 1]
}
```

For a GLB, use `Models/MyModel/MyModel.glb`. Run it with:

```powershell
build\bin\Release\cis565_path_tracer.exe scenes\my_model.json
```

Use `"TYPE": "PBR"` to take glTF base-color, normal, metallic-roughness, and emissive bindings. If the model is too small, huge, misplaced, or facing the wrong way, first adjust `SCALE`, `TRANS`, and `ROTAT`.

> Use `git add -f` only after an explicit licence and scope review for a small, deliberately curated asset. Do not upload an entire downloaded model library.

## Project scale

Static count for the current working tree, excluding third-party ImGui, `external/`, tests, scenes, and documentation:

- **69 C++ / CUDA source files**
- **11,656 non-blank lines of project-owned source**
- One integrated project spanning asset loading, CPU build / GPU traversal BVH, wavefront scheduling, materials and direct-light sampling, post-processing, and profiling

## What is inside

| Area | Implementation |
|---|---|
| **Path transport** | Progressive Monte Carlo path tracing with AA jitter, thin-lens depth of field, Russian roulette, and LCG or scrambled Halton sampling. |
| **Acceleration** | One CPU-built, GPU-traversed world-space BVH; iterative closest-hit traversal and bounded any-hit shadow queries. |
| **Wavefront pipeline** | Paths advance bounce by bounce; material sorting and global, Thrust, or shared-memory stream compaction are runtime-selectable. |
| **Lighting** | Walker/Vose alias-table emissive-triangle sampling, next-event estimation, and power-heuristic MIS. |
| **Materials** | Cosine-weighted diffuse, metallic-roughness GGX, reflection, Fresnel refraction, emission, tangent-space normal maps, and glTF ORM textures. |
| **Assets** | OBJ/MTL and glTF 2.0/GLB; accumulated node transforms, external/embedded images, vertex color, UVs, tangents, and static skin baking. |
| **Display** | CUDA–OpenGL PBO interop, ImGui, HDR bloom, ACES/sRGB, chromatic aberration, vignette, and display-matched PNG output. |
| **Measurement** | GPU/CPU phase profiling, CSV output, scripted analysis, and focused standalone subsystem tests. |

## The hard parts

This was not built by stacking visible effects. Real asset pipelines make several intuitive approaches fail:

- **A glTF mesh is not automatically in world space.** Accumulated node transforms must be applied to positions, normals, and tangents before one global BVH is built.
- **“Skip the last hit” is not a robust self-intersection fix.** Secondary rays use an extent-aware geometric-normal offset and retain the previous triangle id; other nearby geometry can still occlude correctly.
- **Not all textures are colours.** Base colour needs sRGB-to-linear decoding; normal, roughness, metallic, and occlusion textures must remain linear data.
- **A bright image does not prove correct light transport.** Direct-light sampling needs visibility testing and MIS to avoid noise, light leaks, and double-counted energy.
- **GPU performance needs measurement.** Sorting and compaction are runtime switches, not blanket claims; compare profiler data only under controlled scene and hardware settings.

## Renderer configuration

Priority:

```text
CLI flags > explicitly selected --config file > config.local.json > code defaults
```

| Flag | Meaning |
|---|---|
| `--compact=N` | `0` off, `1` global scan, `2` Thrust, `3` shared-memory scan (default) |
| `--sort=N` | Enable material sorting when nonzero (off by default) |
| `--rng=N` | `0` LCG, `1` scrambled Halton |
| `--direct-lighting=N` | Next-event estimation: `0` off, nonzero on (default) |
| `--rr-min-bounces=N` | Override guaranteed bounces; values at least trace depth disable Russian roulette |
| `--benchmark`, `--warmup=N` | Enable profiling and select excluded warm-up iterations |
| `--save-at=N1,N2,...` | Replace image checkpoints for this run |
| `--config=PATH`, `-h`, `--help` | Select a configuration file or display help |

`config.local.json` is user-local. Use `saveAt` or `--save-at=1,10,50,100` for sample-count checkpoints; camera and relevant ImGui setting changes reset accumulation.

## Source map

```text
src/
├── app/                 # GLFW/OpenGL, input, UI, output lifecycle
├── bvh/                 # scene bake, BVH construction, traversal helpers
├── config/              # JSON/CLI configuration merge
├── interactions/        # GGX, diffuse, refraction, textures, normal maps
├── kernels/             # ray generation, traversal, shading, accumulation
├── lighting/            # emissive-triangle alias-table sampling
├── pipeline/            # sort, compaction, post-process dispatch
├── postprocess/         # bloom and display effects
├── profiler/            # phase timing and CSV output
├── scene/               # JSON, OBJ/MTL, glTF/GLB, texture loading
└── stream_compaction/   # global and shared-memory scan implementations
```

- [`src/main.cpp`](src/main.cpp) — application assembly
- [`src/pathtrace.cu`](src/pathtrace.cu) — GPU resource lifetime and render orchestration
- [`src/scene/gltf_loader.cpp`](src/scene/gltf_loader.cpp) — glTF / GLB ingestion
- [`docs/benchmarking-guide.md`](docs/benchmarking-guide.md) — reproducible profiling workflow

## Known boundaries

- glTF alpha/transparency traversal, animated skinning, morph targets, Draco, motion blur, and denoising are not implemented.
- Occlusion textures are loaded but are not yet sampled by shading.
- The root CMake target does not build standalone projects below `tests/`.
- Reproduce image quality and performance on your own GPU, driver, resolution, sample count, and scene; they are not cross-hardware promises.

## Benchmarking

The profiler writes self-describing runs below `profiler_output/`:

```powershell
python scripts/benchmark_runner.py build/bin/Release/cis565_path_tracer.exe --spec scripts/experiments/project3.toml
python scripts/analyze_run.py <run-directory-or-name>
```

See the [benchmarking guide](docs/benchmarking-guide.md) and [output schema](docs/OUTPUT_STRUCTURE.md). A result is evidence for one configuration, not a universal performance promise.

## Credit

This project was initially inspired by the University of Pennsylvania's **CIS 5650: GPU Programming and Architecture**, then independently extended and maintained as a personal CUDA graphics-systems project.
