# 03｜一束光怎样从 HDR 变成你屏幕上的像素？

> **给完全零基础的 CUDA 路径追踪后处理字典**
> 这篇只讲最后一公里：`HDR / Linear / Tone Mapping / ACES 拟合 / sRGB / Bloom / 色差 / 暗角`。

---

## 可直接发布的信息

**标题**
我手写 CUDA 光追的最后一公里：一束 HDR 光，怎样变成屏幕上的像素？

**封面大字**
`ACES 不是滤镜`
`光追的最后一帧发生了什么？`

**封面小字**
从线性 HDR、Bloom 到 sRGB：把“后处理”讲明白。

**正文开头（可原样复制）**

很多人以为路径追踪“算完光线”就结束了。

其实不是。GPU 此时拿到的是可以大于 1 的**线性 HDR 光能数值**；而普通屏幕最后只能接收有限范围的显示信号。把两者接起来，才有这一整条后处理链。

这篇不把 ACES、Tone Mapping、Bloom 当作几个神秘名词。每个词只回答一个明确的问题，再把公式对回我自己的 CUDA 代码。

---

## 推荐的图片卡片顺序

> 不要把所有公式塞进一张图。每张卡只回答一个问题；代码截图请自行按下方“对应代码”截取，不使用 AI 图，也不使用未经授权的引擎截图。

| 卡片 | 页面要回答的问题 | 推荐画面 |
|---|---|---|
| 1 | **路径追踪算完，为什么还不能直接上屏？** | 封面：黑底霓虹字 + “HDR → 屏幕”箭头 |
| 2 | **HDR、Linear、sRGB 分别是什么？** | 三个并列色块；中间写“可相加的光”与“给屏幕看的编码” |
| 3 | **Tone Mapping 到底在压什么？** | 外部授权的 tone-mapping 对比图，或先留占位 |
| 4 | **ACES 是一个滤镜，还是一整套标准？** | “ACES 标准体系”与“本项目的 fitted approximation”双栏 |
| 5 | **Bloom 为什么必须发生在 Tone Mapping 之前？** | `[待补项目同场景：Bloom OFF / ON]` |
| 6 | **高斯模糊为什么拆成横向 + 纵向？** | 代码流程图：阈值 → 横模糊 → 纵模糊 |
| 7 | **色差怎么让画面边缘出现红蓝边？** | 授权的镜头像差示意图 |
| 8 | **暗角怎么只压暗边缘、不碰中心？** | 授权的 vignette 实拍图 |
| 9 | **这条 CUDA 管线真实写了什么？** | 本文的“真实调用顺序”图 |
| 10 | **它做了什么，又没有做什么？** | 结论清单 + 下一篇预告 |

---

## 先用一张图记住全流程

```text
路径追踪每次迭代得到的辐射亮度
        │
        ▼
g_dev.image                         线性 HDR 的“累积和”
        │  ÷ iter
        ├─ 可选：threshold → Gaussian blur → Bloom
        ▼
prepareDisplayKernel                线性 HDR：平均值 + Bloom 相加
        │
        ▼
tonemapKernel                       fitted ACES curve → sRGB 编码
        │
        ├─ 可选：Chromatic Aberration（色差）
        ├─ 可选：Vignette（暗角）
        ▼
sendImageToPBO                      [0,1] → 8-bit 像素 → OpenGL PBO
        │
        ▼
屏幕 / 保存的 PNG
```

**一句话总览：** 先在“光可以相加”的线性 HDR 空间完成 Bloom；再用色调映射把范围压到显示器能承受的区间；最后才施加两个刻意的镜头风格效果。

---

# 一、概念字典：先把词说准

## 1. HDR 是什么？它是不是一种图片格式？

**定义：** HDR（High Dynamic Range）在这里不是 `.hdr` 文件扩展名，而是指像素数值可以远大于 `1.0` 的亮度范围。

- **问题：为什么路径追踪会得到大于 1 的数？**
  一盏很亮的发光面、反射后的高光、或多路径贡献的相加，都可能让一个像素的线性辐射亮度超过普通显示范围。

- **问题：本项目哪一块是 HDR？**
  `g_dev.image` 是路径结束时不断累加 `accumulatedRadiance` 的缓冲；它保存的是原始线性 HDR 累积和，而不是已经能显示的颜色。

- **问题：HDR 是否等于“画面更艳”？**
  不等于。HDR 首先表示**可表示的亮度范围更大**；最后是否更艳、对比是否更强，取决于 Tone Mapping、显示器和创作选择。

```cpp
// src/kernels/accumulation.cu
// 每一条已结束路径，把自己的辐射亮度加回所属像素。
image[path.pixelIndex] += path.accumulatedRadiance;
```

---

## 2. Linear（线性光）是什么？为什么不能跳过它？

**定义：** 在线性光空间，数值的加法和乘法可以对应光能的叠加与缩放。两盏同样的灯从 `1 + 1` 变成 `2`，这个运算才有物理上的直觉。

- **问题：为什么 Bloom 要在线性空间相加？**
  Bloom 是从亮处提取、模糊后再加回原图的光晕。若先做非线性显示编码再相加，数值关系已经被弯曲，亮度比例不再保留。

- **问题：本项目如何保持这一步仍是线性的？**
  `prepareDisplayKernel` 先用 `invIter` 求平均、再把模糊后的 Bloom 加进来；此时尚未调用 `ACESFitted` 或 `LinearToSRGB`。

- **问题：linear 与“没有颜色”是一回事吗？**
  不是。线性图一样有 RGB 颜色；区别只是 RGB 数字表示的是可用于计算的光量，而不是已经针对显示器编码后的信号。

```cpp
// src/postprocess/tonemap.cuh：仍是线性 HDR
glm::vec3 pix = inputImage[idx] * invIter;
if (bloomImage != nullptr && bloomIntensity > 0.0f) {
    pix += bloomIntensity * bloomImage[idx];
}
outputImage[idx] = glm::max(pix, glm::vec3(0.0f));
```

---

## 3. LDR / display-referred（显示参考）是什么？

**定义：** LDR（Low Dynamic Range）指输出落在有限可显示范围内的图像；display-referred 指它已经是“为了某类显示输出而准备”的信号，而非场景中原始光能。

- **问题：本项目的最终范围在哪里被限制？**
  `ACESFitted` 将结果钳到 `[0,1]`；`sendImageToPBO` 再把这个范围映射到 8-bit 的 `0…255`。

- **问题：`imageDisplay` 永远是 LDR 吗？**
  不是。它是复用的临时缓冲：`prepareDisplayKernel` 写入时它仍是线性 HDR；`tonemapKernel` 原地覆盖后，它才是 sRGB `[0,1]` 显示值。读代码时要看**当前阶段**，不能只看变量名。

- **问题：为什么最终还要 clamp？**
  8-bit 像素不能表达负值或超过最大值的分量；代码在写入 PBO 前明确截断到合法字节范围。

---

## 4. Tone Mapping（色调映射）到底做什么？

**定义：** Tone Mapping 是把场景中的宽亮度范围重新分配到有限显示范围的函数。它不是“自动变好看”，也不是把 HDR 文件另存为 PNG。

- **问题：它要解决的冲突是什么？**
  场景里太阳、霓虹、阴影可相差很大；普通 SDR 屏幕没有同样宽的亮度能力。如果直接 clamp，高光会成一大片死白，暗部也更难读。

- **问题：它和 gamma / sRGB 是同一件事吗？**
  不是。Tone Mapping 先决定“高亮压到哪里、暗部与中间调怎样保留”；sRGB 是随后把线性输出编码成显示器常用的非线性信号。

- **问题：Tone Mapping 能修复错误的光照或噪点吗？**
  不能。它只改变最终显示映射；路径采样不足、间接光错误、材质错误都要在渲染阶段解决。

---

## 5. ACES 是什么？本项目真的实现了完整 ACES 吗？

**定义：** ACES（Academy Color Encoding System）是 Academy / ACES 社区维护的一套端到端颜色管理标准与工作流，不是一条单独的“电影滤镜曲线”。官方文档把它描述为从输入、统一场景编码到不同显示输出变换的体系。

- **问题：完整 ACES 的 Output Transform 在做什么？**
  它把 scene-linear ACES 数据转换为面向具体显示设备的输出。ACES 1 中常见的名字是 RRT（Reference Rendering Transform）与 ODT（Output Device Transform）的组合；ACES 2 使用总称 Output Transform。

- **问题：本项目具体实现了什么？**
  它实现的是 **Stephen Hill / MJP BakingLab 的 fitted ACES-style approximation**：输入 3×3 矩阵 → 一条有理多项式曲线 → 输出 3×3 矩阵 → clamp。系数与 [BakingLab 的 `ACES.hlsl`](https://github.com/TheRealMJP/BakingLab/blob/master/BakingLab/ACES.hlsl) 对应。

- **问题：为什么不能把它叫“完整官方 ACES 管线”？**
  这个 CUDA 实现没有完整 ACES 的输入设备变换选择、标准参考变换实现、按目标显示设备选择的输出变换、LUT / 全套颜色管理元数据。因此准确说法是：**“使用了源自 BakingLab 的 fitted ACES 显示曲线近似”**，而不是“完整实现 ACES”。

- **问题：这套近似为什么适合实时或交互式渲染？**
  它用少量逐像素矩阵乘法与有理函数，近似电影化的高光 roll-off；相比完整颜色管理管线，代码和运行成本都更小。但“更小”不代表它可替代影视交付级的完整 ACES 工作流。

> **工业语境，和本项目的边界要分开：**
> ACES 官方文档说明它是贯穿拍摄、VFX、母版与显示输出的颜色管理体系；本项目借用了一个实时渲染常用的拟合风格。两者有关联，但不是同一个实现等级。详见 [ACES 官方概览](https://docs.acescentral.com/background/overview/) 与 [Output Transforms 说明](https://docs.acescentral.com/system-components/output-transforms/)。

---

## 6. sRGB 是什么？它和“伽马校正”为什么总被一起说？

**定义：** sRGB 是常见显示 / 图片编码使用的 RGB 色彩空间与传递函数。这里最关键的是：它不是线性光；把线性数值变成 sRGB 是一次**输出编码**。

- **问题：本项目的线性转 sRGB 公式是什么？**
  对每个 RGB 分量 `c`：

  $$
  C_{sRGB}=
  \begin{cases}
  12.92c, & c\le 0.0031308\\
  1.055c^{1/2.4}-0.055, & c>0.0031308
  \end{cases}
  $$

- **问题：为什么不是简单写 `pow(c, 1/2.2)`？**
  `pow` 只是常见近似；本项目按 sRGB 的分段传递函数实现，暗部有单独的线性段。这个公式可在 [ICC sRGB registry](https://registry.color.org/rgb-registry/srgb) 查到。

- **问题：加载贴图时的 `sRGB → linear` 与这里是不是重复？**
  恰好相反。`src/scene/texture_loader.cpp::linearizeTexels` 在**加载 base color / emissive 颜色贴图时解码**，让着色发生在线性空间；`src/postprocess/tonemap.cuh::LinearToSRGB` 在**最终上屏前编码**。normal、metallic-roughness、occlusion 这类数据贴图不会走颜色解码。

```cpp
// src/postprocess/tonemap.cuh
glm::vec3 lo = c * 12.92f;
glm::vec3 hi = 1.055f * glm::pow(c, glm::vec3(1.0f / 2.4f))
             - glm::vec3(0.055f);
return glm::vec3(mask.x ? hi.x : lo.x,
                 mask.y ? hi.y : lo.y,
                 mask.z ? hi.z : lo.z);
```

---

# 二、核心公式：这段 CUDA 到底算了什么？

## 7. fitted ACES 曲线怎么把高光压下来？

**问题：代码里的 `RRTAndODTFit` 是什么函数？**

它逐通道计算下面的有理函数：

$$
f(x)=\frac{x^2+0.0245786x-0.000090537}
{0.983729x^2+0.432951x+0.238081}
$$

完整的本项目顺序是：

$$
\mathbf{c}_{out}=\operatorname{clamp}\left(
M_{out}\; f(M_{in}\;\mathbf{c}_{linear}),\;0,\;1\right)
$$

其中 `M_in` 和 `M_out` 是两个 3×3 颜色变换矩阵；`f` 对 RGB 各分量分别执行。直觉上，它会把非常亮的值更平滑地收进显示范围，避免简单截断造成的生硬白块。

```cpp
// src/postprocess/tonemap.cuh
__device__ inline glm::vec3 ACESFitted(glm::vec3 color) {
    color = ACESInputMat(color);
    color = RRTAndODTFit(color);
    color = ACESOutputMat(color);
    return glm::clamp(color, glm::vec3(0.0f), glm::vec3(1.0f));
}
```

**问题：为什么本项目先做 fitted curve、后做 sRGB？**
因为 fitted curve 的输入仍应是线性 HDR；它输出已映射到 `[0,1]` 的线性显示范围，随后 `LinearToSRGB` 才负责为 8-bit 显示信号编码。

---

# 三、Bloom：为什么“发光感”不是把亮度拉高？

## 8. Bloom 是什么？它是否真的增加了场景里的光？

**定义：** Bloom 是从高亮区域提取能量、向周围扩散成柔和光晕、再合成回显示图的后处理效果。

- **问题：Bloom 会把光反射到旁边物体上吗？**
  不会。它不回写路径追踪，也不改变下一次光线散射；它只改变最终画面。旁边物体被真实照亮属于直接光 / 间接光传输的问题。

- **问题：本项目的阈值公式是什么？**

  $$
  \mathbf{b}_0=\max\left(\frac{\mathbf{H}}{N}-T,\;0\right)
  $$

  `H` 是 HDR 累积和，`N` 是迭代数，`T` 是 threshold。它是**按 RGB 分量**提取：亮红霓虹可以保留红色光晕，而不是先压成灰度亮度。

- **问题：`threshold = 1.0` 是绝对物理亮度单位吗？**
  不是。它是在当前渲染器的线性数值尺度里做切分；由于场景发光强度、曝光约定并未校准到真实坎德拉，数值应被理解为艺术控制参数，而非通用光度单位。

```cpp
// src/postprocess/bloom.cuh
glm::vec3 pix = inputImage[idx] * invIter;
pix = glm::max(pix - glm::vec3(threshold), glm::vec3(0.0f));
outputImage[idx] = pix;
```

---

## 9. 高斯模糊是什么？为什么拆成两遍？

**定义：** 高斯模糊让中心附近像素权重大、越远权重越小；它产生连续柔和的扩散，而非生硬方块。

- **问题：本项目的单维权重如何计算？**

  $$
  w_i=\frac{\exp\left(-\frac{i^2}{2\sigma^2}\right)}
  {\sum_{j=-r}^{r}\exp\left(-\frac{j^2}{2\sigma^2}\right)}
  \quad,\quad i\in[-r,r]
  $$

  分母用于归一化，让所有权重之和为 `1`。

- **问题：为什么不是一次 2D 大卷积？**
  二维 Gaussian 可分离：先横向卷积、再纵向卷积，结果等价于二维 Gaussian。半径为 `r` 时，直接二维核每个像素约需 `(2r+1)^2` 次读取；分离后约为 `2(2r+1)` 次。NVIDIA 的 [GPU Gems Real-Time Glow](https://developer.nvidia.com/gpugems/gpugems/part-iv-image-processing/chapter-21-real-time-glow) 也解释了这种从平方量级降为线性量级的做法。

- **问题：代码怎样减少重复显存读取？**
  `blurHorizontal` 与 `blurVertical` 把当前 tile 和两侧 halo 读入 shared memory，再在块内做卷积。这是实现层面的优化；本文不把它当作未经测量的性能结论。

```cpp
// src/postprocess/bloom.cuh
for (int k = -radius; k <= radius; k++) {
    float w = weights[k + radius];
    float3 p = tile[radius + tid + k];
    sum.x += w * p.x;
    sum.y += w * p.y;
    sum.z += w * p.z;
}
```

---

## 10. 为什么 Bloom 必须在 Tone Mapping 之前？

**问题：能不能先 ACES，再给白色高光做模糊？**
可以做出某种“发光滤镜”，但那不是本项目选择的链路。

本项目的顺序是：

$$
\mathbf{D}_{linear}=\frac{\mathbf{H}}{N}+I\cdot G\left(\max\left(\frac{\mathbf{H}}{N}-T,0\right)\right)
$$

$$
\mathbf{D}_{sRGB}=\operatorname{sRGB}\left(\operatorname{ACESFit}(\mathbf{D}_{linear})\right)
$$

先在 HDR 里比较阈值、模糊、相加，亮处和暗处的数值差还存在；若先压成 `[0,1]`，极亮区域之间的差异已被压缩，阈值与相加的语义会改变。

> **工业语境：** 这不是本项目独有的排法。NVIDIA 的线性色彩章节明确建议把 gamma correction 放在后处理链的最后阶段；Unreal 文档也区分了 Tone Mapping 前的 HDR 输入和默认的 Tone Mapping 后 LDR 输入。它们说明的是同一个原则：**先确认效果要作用于 scene/HDR 还是 display/LDR，再决定它的位置。** 不代表本项目算法与任何引擎逐项相同。
> 参考：[NVIDIA GPU Gems 3, The Importance of Being Linear](https://developer.nvidia.com/gpugems/gpugems3/part-iv-image-effects/chapter-24-importance-being-linear)；[Unreal Post Process Materials](https://dev.epicgames.com/documentation/unreal-engine/post-process-materials-in-unreal-engine)。

---

# 四、镜头风格效果：它们为什么放在最后？

## 11. Chromatic Aberration（色差）是什么？

**定义：** 色差是不同波长的光在镜头中偏折 / 成像位置不完全相同造成的颜色边缘分离。这里实现的是一个**可控的径向屏幕空间近似**，不是逐片真实镜头仿真。

- **问题：本项目如何计算“向外”与“向内”？**
  对像素到画面中心的向量 `d=(dx,dy)`，令 `u=d/|d|`，再令偏移量 `s = intensity·|d|`：

  $$
  \begin{aligned}
  R' &= R(\mathbf{p}+s\mathbf{u})\\
  G' &= G(\mathbf{p})\\
  B' &= B(\mathbf{p}-s\mathbf{u})
  \end{aligned}
  $$

  红色从更靠外的位置取样，蓝色从更靠内的位置取样，绿色留在原像素。

- **问题：为什么边缘比中心明显？**
  偏移量正比于距中心距离；画面中心 `|d|≈0`，偏移自然接近零。

- **问题：为什么不用 nearest-neighbor 直接拿一个像素？**
  代码使用 `sampleBilinear` 进行双线性插值，减少亚像素偏移带来的台阶感；边界坐标会 clamp 到合法像素范围。

```cpp
// src/postprocess/chromatic_aberration.cuh
float shift = intensity * dist;
glm::vec3 rSample = sampleBilinear(srcImage, W, H, x + dirX * shift, y + dirY * shift);
glm::vec3 bSample = sampleBilinear(srcImage, W, H, x - dirX * shift, y - dirY * shift);
dstImage[idx] = glm::vec3(rSample.x, srcImage[idx].y, bSample.z);
```

- **问题：它为什么在 Tone Mapping + sRGB 之后？**
  这是本项目的创作选择：把色差视为最终显示图上的镜头风格，而不是路径追踪里的光学模型。因此它读写的是 sRGB `[0,1]`。这不等价于“真实相机传感器一定这样算”。

> **工业语境：** Unreal 的后处理文档也把 Chromatic Aberration 定义为模拟现实镜头颜色偏移，并提供 Intensity / Start Offset 一类艺术参数；该引擎的具体算法与本项目不同，不能直接对比参数数值。
> 参考：[Unreal Engine Post Process Effects](https://dev.epicgames.com/documentation/unreal-engine/post-process-effects-in-unreal-engine)。

---

## 12. Vignette（暗角）是什么？

**定义：** 暗角是画面从中心向边缘逐渐变暗的效果。真实镜头可能出现它；在游戏和渲染中，它也常作为引导视觉注意力的风格参数。

- **问题：本项目怎样保证中心不变、角落最暗？**
  先把像素到中心距离归一化为 `n∈[0,1]`，再计算：

  $$
  F=\max\left(1-I\cdot n^e,\;0\right),\qquad \mathbf{C}'=F\mathbf{C}
  $$

  `I` 是 intensity，`e` 是 exponent。中心 `n=0` 时 `F=1`；最远角 `n=1` 时，暗化程度由 `I` 决定。

- **问题：exponent 有什么用？**
  `e` 小，暗化更早、更宽；`e` 大，暗角被推到更靠近边缘的位置。它控制的是曲线形状，不是亮度总量。

- **问题：本项目的暗角是真实镜头模型吗？**
  不是。它是一个简单的径向幂函数，目的是给出稳定、易调的艺术控制；没有模拟光阑、光学遮挡或镜头的完整 cos⁴ 定律。

```cpp
// src/postprocess/vignette.cuh
float ndist  = fminf(dist / maxDist, 1.0f);
float factor = 1.0f - intensity * powf(ndist, exponent);
dstImage[idx] = srcImage[idx] * fmaxf(factor, 0.0f);
```

> **工业语境：** Unreal 将 Vignette 列为 Image Effect，并把其 Intensity 描述为控制屏幕角落暗化。相同的是“效果类别”和艺术控制思路，不是同一条公式。
> 参考：[Unreal Vignette documentation](https://dev.epicgames.com/documentation/unreal-engine/vignette?application_version=4.27)。

---

# 五、把概念映射回这份 CUDA 工程

## 13. 真实调用顺序是什么？

**问题：这些 kernel 是在哪儿被串起来的？**
`src/pathtrace.cu::pathtrace(...)` 在每次迭代的末尾调用 `runPostProcess(...)`；真正的调度函数位于 `src/pipeline/postprocess.cuh`。

| 阶段 | 实际函数 / kernel | 输入 → 输出 | 是否可选 |
|---|---|---|---|
| 累积 | `gatherTerminatedPaths` | paths → `g_dev.image` | 路径生命周期决定 |
| 亮部提取 | `thresholdExtract` | HDR average → `bloomBufA` | Bloom 开启且 intensity > 0 |
| 横向模糊 | `blurHorizontal` | `bloomBufA` → `bloomBufB` | 同上 |
| 纵向模糊 | `blurVertical` | `bloomBufB` → `bloomBufA` | 同上 |
| 平均与合成 | `prepareDisplayKernel` | accumulation + bloom → `imageDisplay` | 始终执行 |
| 显示映射 | `tonemapKernel` | `imageDisplay` → 原地覆盖 | 始终执行 |
| 色差 | `chromaticAberrationKernel` | `imageDisplay` → `bloomBufB` | CA 开启且 intensity > 0 |
| 暗角 | `vignetteKernel` | CA result / display → `imageDisplay` | Vignette 开启且 intensity > 0 |
| 上屏 | `sendImageToPBO` | `imageDisplay` → OpenGL PBO | 始终执行 |

**问题：为什么色差还能复用 Bloom 的缓冲？**
Bloom 的纵向模糊结束后，`bloomBufB` 不再承载最终 Bloom 结果；因此色差把它作为 scratch buffer。若只开色差、不打开暗角，代码做一次 device-to-device copy 把结果送回 `imageDisplay`；若两者都开，暗角直接读取这块 scratch buffer，少一次额外 copy。

**问题：保存 PNG 会不会和屏幕不一致？**
按代码意图不会：`src/pathtrace.cu::pathtraceCopyDisplayToHost()` 复制的是后处理完成的 `imageDisplay`，而不是原始 HDR `g_dev.image`。这是“保存显示结果”这条路径的静态代码事实；本文没有运行渲染来主张视觉验证。

---

## 14. 配置项应该怎样读？

所有启动配置由 `config.local.json` 读取，范围由 `src/config/config.h` 约束，ImGui 控件位于 `src/app/render_ui.cpp`。

| 效果 | 代码默认值 | UI / 配置允许范围 | 每个参数回答的问题 |
|---|---:|---:|---|
| Bloom enabled | `false` | 开 / 关 | **是否启用亮部光晕？** |
| Bloom threshold | `1.0` | `0.1…10.0` | **多亮才参与光晕？** |
| Bloom intensity | `0.5` | `0…2` | **光晕加回多少？** |
| Bloom radius | `10` | `1…32` | **扩散到多宽？** |
| Bloom sigma | `5.0` | JSON 可设置 | **高斯权重衰减多快？** |
| CA enabled | `false` | 开 / 关 | **是否启用红蓝边？** |
| CA intensity | `0.003` | `0…0.008` | **边缘通道偏移多远？** |
| Vignette enabled | `false` | 开 / 关 | **是否启用暗角？** |
| Vignette intensity | `0.5` | `0…1` | **角落压暗多少？** |
| Vignette exponent | `2.0` | `0.5…8` | **从中心到边缘过渡多急？** |

**一个细节：** UI 调整 Bloom radius 时，`src/pathtrace.cu::setBloomRadius` 会同时把 `sigma` 设为 `radius × 0.5`；而 JSON 可以单独提供 `sigma`。这不是通用 Bloom 规则，而是此项目的参数约定。

---

# 六、三句最容易说错的话

1. **“ACES 就是一层滤镜。”**
   不准确。ACES 本身是颜色管理体系；本项目使用的是一条 source-backed 的 fitted approximation。

2. **“Bloom 让场景真的更亮。”**
   不准确。它改变最终显示画面，不产生额外的路径追踪光照贡献。

3. **“sRGB 就是把颜色乘个 gamma。”**
   不准确。这里它是特定的分段输出编码；而且要和加载贴图时反向的 sRGB-to-linear 解码区分开。

---

# 七、可以合法复用的外部配图来源

> **使用方式：** 以下均给出原始文件页、作者与许可证。请自行从原页面下载原图，发布图上保留署名；不要直接热链，不要把署名裁掉。CC BY-SA 素材若被改图，需遵守其署名与相同方式共享要求；如果平台发布方式无法满足该条件，就改用下方的 `[待补项目对比图]` 占位。

1. **Tone Mapping 方法对比**（适合卡片 3）
   [Wikimedia Commons: *Tone Mapping Methods.jpg*](https://commons.wikimedia.org/wiki/File:Tone_Mapping_Methods.jpg)
   署名：Hdruser（基于 Axel Jacobs 的 HDRI sample scene）；许可证：CC BY-SA 2.0。
   用途：说明“同一 HDR 场景，经不同 tone-mapping operator 会呈现不同显示结果”。不要把它误说成 ACES 对比。

2. **色差的镜头示意**（适合卡片 7）
   [Wikimedia Commons: *Chromatic aberration lens diagram.svg*](https://commons.wikimedia.org/wiki/File:Chromatic_aberration_lens_diagram.svg)
   署名：DrBob；许可证：CC BY-SA 3.0 / GFDL。
   用途：解释“不同颜色焦点不同”；它说明物理灵感，不是本项目 screen-space 近似的逐像素过程图。

3. **色差实拍样例**（若卡片 7 想用照片而非示意）
   [Wikimedia Commons: *ChromaticAberrationInLens.jpg*](https://commons.wikimedia.org/wiki/File:ChromaticAberrationInLens.jpg)
   署名：Willm2028；许可证：CC BY-SA 4.0。
   用途：解释高对比边缘的颜色分离；与上一张二选一即可。

4. **暗角实拍样例**（适合卡片 8）
   [Wikimedia Commons: *Black and white vignetting.jpg*](https://commons.wikimedia.org/wiki/File:Black_and_white_vignetting.jpg)
   作者：ArionStar；许可证：CC0 1.0。
   用途：直观说明中心与边缘的亮度差；即使 CC0，也建议在笔记末尾保留来源链接以方便读者追溯。

---

# 八、发布前最后核对

- [ ] 把卡片 5 的 `[待补项目同场景：Bloom OFF / ON]` 换成同一相机、同一 SPP、只切 Bloom 的两张图。
- [ ] 把卡片 9 的流程图排成竖版；不要把本篇所有代码截图都塞进去。
- [ ] 若用 CC BY / CC BY-SA 外部图，保留作者、来源页、许可证与“是否修改”说明。
- [ ] 不写“完整 ACES 实现”“工业级同款公式”“真实光学镜头模拟”这类超出当前代码证据的表述。
- [ ] 笔记末尾只留一个问题：**“下一篇想看我怎么把 GGX / metallic-roughness 公式翻译成 CUDA 吗？”**

---

## 本文的代码证据范围

本文对本仓库的描述来自静态检查：

- `src/pipeline/postprocess.cuh`
- `src/postprocess/tonemap.cuh`
- `src/postprocess/bloom.cuh`
- `src/postprocess/chromatic_aberration.cuh`
- `src/postprocess/vignette.cuh`
- `src/kernels/accumulation.cu`
- `src/pathtrace.cu`、`src/pathtrace.h`
- `src/config/config.h`、`src/config/config.cpp`
- `src/app/render_ui.cpp`

没有为本文构建或运行渲染器；所以这里的“真实”指**代码当前写出的数据流和公式**，不替代实际画面、性能或兼容性验证。
