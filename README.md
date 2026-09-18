<div align="center">

# CUDA Path Tracer

### charlesAcmen 独立维护的 CUDA / C++ 图形系统项目

**简体中文** · [English](README_EN.md)

<img src="https://img.shields.io/badge/C%2B%2B-17-00599C?style=for-the-badge&logo=cplusplus&logoColor=white" alt="C++17" />
<img src="https://img.shields.io/badge/CUDA-Parallel%20Rendering-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA" />
<img src="https://img.shields.io/badge/OpenGL-CUDA%20Interop-5586A4?style=for-the-badge&logo=opengl&logoColor=white" alt="OpenGL" />
<img src="https://img.shields.io/badge/glTF-2.0-FFCA28?style=for-the-badge&logo=khronosgroup&logoColor=black" alt="glTF 2.0" />
<img src="https://img.shields.io/badge/Windows-Visual%20Studio%202022-0078D4?style=for-the-badge&logo=windows&logoColor=white" alt="Windows" />
<img src="https://img.shields.io/badge/CMake-3.24%2B-064F8C?style=for-the-badge&logo=cmake&logoColor=white" alt="CMake" />
<img src="https://img.shields.io/badge/Renderer-Wavefront%20Path%20Tracing-8A2BE2?style=for-the-badge" alt="Wavefront path tracing" />

</div>

> 这是一个独立持续迭代的 CUDA 波前路径追踪器，用于探索 GPU 渲染、资产管线与图形系统工程。

## Showcase / 渲染作品

<p align="center">
  <img src="1.jpg" width="31%" alt="GTA-inspired material showcase poster" />
  <img src="2.jpg" width="31%" alt="Vice City-inspired scene showcase poster" />
  <img src="3.jpg" width="31%" alt="Reflective and refractive material showcase poster" />
</p>

<p align="center"><em>三张由渲染输出重新编排的艺术海报：材质、资产加载和场景构图实验。</em></p>

<p align="center">
  <img src="history/rockstar_gallery.png.2026-09-01_06-12-43z.5000samp.png" width="78%" alt="Archived CUDA Path Tracer gallery render" />
</p>

<p align="center"><em>开发归档中的路径追踪 Gallery 场景。</em></p>

`history/` 保存了部分真实开发期渲染结果，而不是用合成宣传图替代过程证据。仓库中出现的第三方角色、商标和源资产仍归各自权利人所有，仅用于渲染器的测试与展示。

## 先跑起来 / Run on Windows

### 环境要求

- NVIDIA GPU，以及与编译器兼容的 CUDA Toolkit
- CMake 3.24+、C++17 编译器、支持 OpenGL 的显示环境
- Visual Studio 2022，并安装 CUDA 的 Visual Studio Integration

仓库已包含 Windows 端所需的 GLFW、GLEW、GLM 依赖。

```powershell
cmake -B build
cmake --build build --config Release
build\bin\Release\cis565_path_tracer.exe scenes\cornell_box.json
```

从 `scenes/cornell_box.json` 开始：成功启动后会打开渐进式渲染窗口，最终 PNG 会写到 `outputs/<scene-name>/<UTC-run-id>/`。

| 输入 | 操作 |
|---|---|
| `W` `A` `S` `D`、`Space`、`Left Shift` | 自由飞行移动 |
| 左拖 / 右拖 / 滚轮 / 中拖 | 旋转 / 推拉 / 平移 |
| `R` | 恢复场景中加载的相机 |
| `P` | 保存当前显示图像 |
| `Esc` | 保存并退出 |

## 导入 glTF / GLB 模型

网格路径相对于场景 JSON 解析。下载的模型请放进 `scenes/Models/`：该目录已针对**新增**资源默认忽略，不会误传大型纹理与模型缓存；已有已跟踪资产和现有场景均会保留。

1. 从 [Khronos glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) 等来源下载模型，并保留其自身的授权与署名信息。
2. 将完整资源文件夹拷贝到 `scenes/Models/<ModelName>/`。
   - `.gltf` 必须连同引用的 `.bin` 和图片一起保留。
   - `.glb` 通常是单文件资源。
3. 复制现有模板（如 `scenes/boombox.json`），修改其中的对象资产条目；场景 JSON 可追踪，模型文件默认不追踪。

```json
{
  "FILE": "Models/MyModel/glTF/MyModel.gltf",
  "MATERIAL": "my_pbr_material",
  "TRANS": [0, 1, 0],
  "ROTAT": [0, 180, 0],
  "SCALE": [1, 1, 1]
}
```

如果是 GLB，路径写为 `Models/MyModel/MyModel.glb`。随后运行：

```powershell
build\bin\Release\cis565_path_tracer.exe scenes\my_model.json
```

给材质使用 `"TYPE": "PBR"`，可由 glTF 的 base color、normal、metallic-roughness 与 emissive 绑定驱动。模型过小、过大、偏移或朝向不对时，优先调整 `SCALE`、`TRANS`、`ROTAT`。

> 只有经过明确许可审查、确实希望发布的少量资源，才应使用 `git add -f` 单独加入；不要将整个模型库上传。

## 工作量快照 / Project scale

当前工作树的自有渲染器源码（排除第三方 ImGui、`external/`、测试、场景与文档）包含：

- **69 个 C++ / CUDA 源文件**
- **11,656 行非空自有源码**
- 资产加载、CPU 构建 / GPU 遍历 BVH、波前调度、材质与直接光采样、后处理、性能分析均在同一工程中闭环

这些数字是当前工作树的静态统计，不把第三方依赖或模型资产计入个人实现量。

## 核心实现 / What is inside

| 模块 | 实现内容 |
|---|---|
| **Path transport** | 渐进式 Monte Carlo 路径追踪、AA 抖动、薄透镜景深、Russian roulette、LCG / scrambled Halton 随机序列。 |
| **Acceleration** | CPU 构建、GPU 遍历的单一世界空间 BVH；迭代 closest-hit 和有界 any-hit 阴影查询。 |
| **Wavefront pipeline** | 路径按 bounce 推进；可切换材质排序，以及 global / Thrust / shared-memory 三类流压缩。 |
| **Lighting** | Walker/Vose alias table 的发光三角形采样、next-event estimation 与 power-heuristic MIS。 |
| **Materials** | 余弦加权漫反射、metallic-roughness GGX、反射、Fresnel 折射、发光、切线空间法线贴图和 glTF ORM。 |
| **Assets** | OBJ/MTL、glTF 2.0/GLB、节点层级变换、外置/嵌入图片、vertex color、UV、tangent 与静态 skin baking。 |
| **Display** | CUDA–OpenGL PBO interop、ImGui、HDR bloom、ACES/sRGB、chromatic aberration、vignette 及显示一致的 PNG 输出。 |
| **Measurement** | GPU/CPU phase profiler、CSV 输出、脚本化分析和独立子系统测试。 |

## 最费心的地方 / The hard parts

这不是单纯堆叠“看起来有效”的渲染特效；下列直觉都会在真实资产管线中出错：

- **glTF mesh 并不天然在 world space。** 节点层级的累计变换必须同时作用于位置、法线与切线，然后才能构建统一 BVH。
- **“跳过上一命中”并不是鲁棒的 self-intersection 修复。** 次级光线使用按场景尺度适配的几何法线偏移，并记录前一三角形 id；其余相邻几何仍然可以正确遮挡。
- **并非所有纹理都是颜色。** Base-color 要执行 sRGB-to-linear；normal、roughness、metallic、occlusion 必须保持在线性数据空间。
- **亮起来不等于光传输正确。** 直接光采样若没有可见性查询与 MIS，会带来噪声、漏光或能量重复计算。
- **GPU 性能需要测量，不是口号。** 材质排序和流压缩保留为运行时开关；只有在同一场景、分辨率、样本数和硬件条件下的 profiler 数据才可比较。

## 运行配置 / Renderer configuration

优先级：

```text
CLI flags > explicitly selected --config file > config.local.json > code defaults
```

| 参数 | 含义 |
|---|---|
| `--compact=N` | `0` 关闭，`1` global scan，`2` Thrust，`3` shared-memory scan（默认） |
| `--sort=N` | 非零启用材质排序（默认关闭） |
| `--rng=N` | `0` LCG，`1` scrambled Halton |
| `--direct-lighting=N` | `0` 关闭 NEE，非零开启（默认） |
| `--rr-min-bounces=N` | 覆盖保证反弹次数；不小于 trace depth 时关闭 Russian roulette |
| `--benchmark`、`--warmup=N` | 启用 profiler，并设置排除的 warm-up iterations |
| `--save-at=N1,N2,...` | 覆盖本次运行的图像 checkpoint |
| `--config=PATH`、`-h`、`--help` | 选择配置文件或显示帮助 |

`config.local.json` 是用户本地配置。可用 `saveAt` 或 `--save-at=1,10,50,100` 保存指定样本数的图像；相机和相关 ImGui 设置变化会重置 accumulation。

## 源码地图 / Source map

```text
src/
├── app/                 # GLFW/OpenGL、输入、UI、输出生命周期
├── bvh/                 # scene bake、BVH 构建和遍历辅助
├── config/              # JSON/CLI 配置合并
├── interactions/        # GGX、diffuse、refraction、texture、normal map
├── kernels/             # ray generation、traversal、shading、accumulation
├── lighting/            # emissive-triangle alias-table sampling
├── pipeline/            # sort、compaction、post-process dispatch
├── postprocess/         # bloom 与显示效果
├── profiler/            # phase timing 与 CSV
├── scene/               # JSON、OBJ/MTL、glTF/GLB、texture loading
└── stream_compaction/   # global 与 shared-memory scan
```

- [`src/main.cpp`](src/main.cpp) — 应用装配入口
- [`src/pathtrace.cu`](src/pathtrace.cu) — GPU 资源生命周期与渲染编排
- [`src/scene/gltf_loader.cpp`](src/scene/gltf_loader.cpp) — glTF / GLB 加载
- [`docs/benchmarking-guide.md`](docs/benchmarking-guide.md) — 可复现性能分析流程

## 当前边界 / Known boundaries

- 尚未实现 glTF alpha/transparency traversal、动态 skinning、morph targets、Draco、motion blur 与 denoising。
- Occlusion texture 已加载，但当前 shading 尚未采样。
- 根 CMake 目标不构建 `tests/` 下的独立项目。
- 渲染质量与性能请在自己的 GPU、驱动、分辨率、样本数和场景上复现；它们不是跨硬件的承诺。

## 性能分析 / Benchmarking

Profiler 将自描述运行目录写到 `profiler_output/`：

```powershell
python scripts/benchmark_runner.py build/bin/Release/cis565_path_tracer.exe --spec scripts/experiments/project3.toml
python scripts/analyze_run.py <run-directory-or-name>
```

参见 [benchmarking guide](docs/benchmarking-guide.md) 和 [output schema](docs/OUTPUT_STRUCTURE.md)。输出只代表特定配置下的证据，不是普适性能承诺。

## 致谢 / Credit

项目最初受到宾夕法尼亚大学 **CIS 5650: GPU Programming and Architecture** 课程的启发，并在此基础上作为个人 CUDA 图形系统项目独立扩展与维护。
