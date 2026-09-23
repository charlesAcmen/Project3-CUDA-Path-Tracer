# 手写 CUDA 光追｜从 Phong 到 GGX：PBR 到底在算什么？

> **笔记定位**：给从没学过图形学的人看的 PBR 入门，同时把每个核心公式落到本项目的真实 CUDA 实现。
> **这篇只讲不透明表面**：金属、塑料、油漆、石头、皮革等。玻璃的折射、IOR、全反射会在下一篇单独讲，避免把两个问题搅在一起。
> **阅读承诺**：每个术语先给一句能查的定义，再给它在公式和代码里的位置；没有拿本项目渲染图冒充验证。

---

## 发布包

**标题**
`从 Phong 到 GGX：PBR 到底在算什么？我把金属、粗糙度和法线贴图写进了 CUDA 光追`

**封面大字**

```text
PBR 到底在算什么？
Phong  →  GGX
金属 / 粗糙度 / 法线贴图
```

**封面小字**
`不是“调材质参数”，而是每一束光在表面的一次物理选择。`

**建议图文页序（10 页）**

| 页 | 大标题 | 这一页只回答什么 |
|---:|---|---|
| 1 | PBR 到底在算什么？ | 封面：Phong → GGX |
| 2 | PBR 不是一个“滤镜” | 它是“入射光往哪里反射、反射多少”的规则 |
| 3 | Phong 为什么不够用了？ | 历史模型与它缺少的物理约束 |
| 4 | 金属度和粗糙度分别改什么？ | 两个滑条不是“亮度”和“模糊” |
| 5 | 一条 PBR 公式，三件事 | 微表面朝向 D、遮挡 G、菲涅耳 F |
| 6 | GGX：粗糙表面的高光为什么有长尾 | NDF 与 roughness 的关系 |
| 7 | GPU 实际怎么抽样一束光？ | GGX 半程向量 + PDF，避免盲目撒光线 |
| 8 | 一张 ORM 贴图为什么能装多个参数？ | G=roughness，B=metallic，必须线性读取 |
| 9 | 法线贴图为什么不是“蓝色纹理”？ | `[0,1] → [-1,1]` 与 TBN 坐标系 |
| 10 | 工业标准与本项目边界 | glTF / Filament 对照；什么已实现、什么没有声称 |

---

## 先查词：读完这一栏再看公式

| 词 | 一句话定义 | 别把它当成 |
|---|---|---|
| **PBR** | Physically Based Rendering：用满足基本光学约束的材质模型，描述光与表面如何交换能量。 | 一个固定的 shader 或“更真实”的后期滤镜。 |
| **BRDF** | Bidirectional Reflectance Distribution Function：给定入射方向和出射方向，表面在这对方向之间反射光的比例函数。 | 一张贴图。 |
| **baseColor** | 材质的基础颜色：对非金属主要是漫反射颜色；对金属主要是正视角反射颜色 `F0`。 | 屏幕上最后看到的颜色。 |
| **metallic** | 金属混合参数 `m∈[0,1]`：从非金属 BRDF 过渡到金属 BRDF。 | “金属亮度”。 |
| **roughness** | 粗糙度 `r∈[0,1]`：控制微小表面法线有多分散，因此控制镜面高光有多集中。 | 直接对画面做模糊。 |
| **microfacet / 微表面** | 把一个看似平滑的面想成大量微小镜子；宏观粗糙感来自这些小镜子的朝向分布。 | 真正新增的三角形。 |
| **NDF** | Normal Distribution Function：某个微表面法线方向出现得有多频繁。 | 一张“法线贴图”。 |
| **Fresnel / 菲涅耳项** | 同一材料在掠射角通常比正视角更容易反射；`F` 给出这部分反射比例。 | 只属于玻璃的效果。 |
| **F0** | 正视角反射率。glTF 金属度工作流中，非金属用约 `0.04`，金属由 baseColor 给出。 | 任意贴图颜色。 |
| **normal map / 法线贴图** | 用 RGB 编码“用于着色的局部方向”，让低模看起来有细节。 | 改变真实轮廓或碰撞体的位移贴图。 |
| **linear / sRGB** | linear 是可做乘法、插值和光照计算的数值空间；sRGB 是更适合存储和显示的编码曲线。 | 两种可以混着算的 RGB。 |

---

## 01｜PBR 到底解决什么问题？

**定义：PBR 不是让物体“自动真实”，而是让材质在不同灯光下仍遵守同一套反射规则。**

屏幕像素的颜色并不是“材质颜色”本身，而是光线到达表面后，表面把其中一部分能量送向相机的结果。把它压缩成一句话：

\[
\text{出射光} = \text{入射光} \times \text{表面如何分配反射}
\]

BRDF 就是后半句的数学名字。它至少要回答三件事：

1. 表面朝向不同方向的微小镜子有多少？
2. 它们会不会被周围微表面挡住？
3. 在这个入射角，光有多少真的反射、多少进入材料？

PBR 的价值不是“公式更长”，而是让**材质参数**和**灯光**分工：金属在暖光、冷光、弱光下仍应像同一种金属；灯光变了，画面变，但材质定义不该跟着重画一遍。

> **工业对照，而非营销话术**：glTF 2.0 将 metallic-roughness 定义为跨平台材质表示；它也明确允许具体 BRDF 因性能和资源限制而不同。Google 的 Filament 文档公开的标准模型则采用 Cook–Torrance 微表面项、GGX、Smith-GGX 与 Schlick Fresnel。下面的项目实现对应这条常见路线，但不宣称与任意商用引擎逐像素相同。见文末来源 [1]、[2]。

---

## 02｜Phong 是什么？为什么要从它走向 GGX？

**定义：Phong 是一个历史上极重要的经验高光模型；它用一个幂函数把高光集中在理想反射方向附近。**

经典写法可以记为：

\[
L_o = k_d\,L_i\,(N\!\cdot\!L) + k_s\,L_i\,(R\!\cdot\!V)^n
\]

| 符号 | 意义 |
|---|---|
| `L_i` / `L_o` | 入射光 / 朝相机离开的光 |
| `N` | 表面法线 |
| `L` | 从表面指向光源的方向 |
| `V` | 从表面指向相机的方向 |
| `R` | `L` 关于 `N` 的理想镜面反射方向 |
| `k_d` / `k_s` | 漫反射 / 高光颜色权重 |
| `n` | shininess，高时高光更尖 |

它的直觉很好：`(R·V)^n` 只有在观察方向接近镜面反射方向时才大。但它没有天然回答“同一份能量能不能同时被漫反射和高光各拿一遍”“掠射角为什么更亮”“金属的有色镜面反射从哪里来”。这些正是 PBR 接手的地方。

### 必须划清的项目事实：Phong 在这里是**归档历史**，不是当前渲染路径

> **请勿把这一节写成“项目现在仍使用 Phong”。**
>
> 本仓库的 [`src/interactions/legacy_phong_v1.cuh`](../../src/interactions/legacy_phong_v1.cuh) 从文件头就写明：它是 **v1.0 archive / NOT compiled / NOT called**。当前 `interactions.cu` 使用统一的 metallic-roughness GGX 路径；归档文件仅保留，便于复盘 v1 → v2 的设计升级。

归档版本的两个真实细节，正好说明差异：

```cpp
// 归档 Phong：roughness 映射为一个幂指数
exponent = (2.0f / (r * r)) - 2.0f;
cosTheta = powf(xi1, 1.0f / (exponent + 1.0f));

// 归档 Phong：固定镜面色，没有 Fresnel 项
pathSegment.color *= m.specular.color;
```

它的采样瓣是 `cos^n(θ)`，镜面颜色是固定的；而当前 GGX 会同时计算粗糙微表面分布、可见性与随角度变化的菲涅耳反射，并把漫反射/镜面反射作为同一材质里的两条分支处理。

---

## 03｜metallic 和 roughness 分别在控制什么？

### baseColor：它为什么在金属和塑料上含义不同？

**定义：baseColor 是材质的基础反射颜色，但在 metallic-roughness 工作流中会随 `metallic` 改变物理角色。**

- `metallic = 0`（非金属 / dielectric）：baseColor 主要是漫反射色，例如红色塑料、木头、石头。
- `metallic = 1`（金属 / conductor）：baseColor 主要变成正视角镜面反射色 `F0`，例如金色金属的黄。
- `0 < metallic < 1`：是工作流中的连续混合，适合含涂层、脏污、混合材质或纹理过渡；它不等价于“自然界存在半金属塑料”这种口语判断。

当前项目的关键式：

\[
F_0 = \operatorname{mix}((0.04,0.04,0.04),\;\text{baseColor},\;m)
\]

\[
\text{diffuseColor}=\text{baseColor}\,(1-m)
\]

`mix(a,b,m)` 就是 `(1-m)a + mb`。所以 `m` 越接近 1，漫反射份额越接近 0，镜面 `F0` 越接近有色的 baseColor。`0.04` 是 glTF metallic-roughness 对常见非金属的约定值，不是宇宙常数。[1]

### roughness：为什么它会改变倒影，而不是只让画面变糊？

**定义：roughness 控制微表面法线朝向的离散程度。**

- `r → 0`：绝大多数微小镜子几乎同向，反射集中，接近理想镜子。
- `r → 1`：微小镜子方向更分散，同一束光被送往更多方向，高光更宽、更暗、更柔。

项目将艺术家输入的 `r` 转为 GGX 参数：

\[
\alpha = r^2
\]

这不是多余平方：`r` 是便于调节的感知参数，`α` 是微表面分布使用的宽度参数。当前代码随后在 GGX NDF 内部使用 `α²`，因此低粗糙区域变化很敏感——这正是从镜面到磨砂的非线性过渡。

### ORM：为什么一张贴图能同时装多个材质参数？

**定义：ORM 是把多个彼此独立的标量塞进 RGB 通道的存储约定，不是颜色照片。**

glTF 核心 metallic-roughness 规定：

| 通道 | 用途 | 当前项目是否读取 |
|---|---|---|
| `G` | roughness | 是，`roughness = G × roughnessFactor` |
| `B` | metallic | 是，`metallic = B × metallicFactor` |
| `R` | metallic-roughness 计算不使用 | 本项目的 AO 是单独绑定/保存；当前 shading 未采样 AO |

`G/B` 是数据，不是显示颜色，所以必须按 **linear** 读取。把 ORM 当 sRGB 解码会扭曲粗糙度和金属度，等于把材质参数改坏了。[1]

---

## 04｜GGX 的三个字母 D、G、F，各自在防什么错？

先统一方向。下图里：

\[
H=\frac{V+L}{\lVert V+L\rVert}
\]

| 符号 | 字典式定义 |
|---|---|
| `N` | 宏观表面法线：三角形/平滑表面此处“朝哪里”。 |
| `V` | 从命中点指向观察者（在路径追踪里是上一段光线的反方向）。 |
| `L` | 从命中点指向下一段出射/光源方向。 |
| `H` | 半程向量：恰好能把 `V` 反射到 `L` 的那片微小镜子的法线方向。 |
| `N·V`、`N·L` | 夹角余弦。越接近 1 越正对表面，越接近 0 越掠射。 |

当前项目使用的 Cook–Torrance 型镜面 BRDF 是：

\[
f_{\text{specular}}(V,L) =
\frac{D(N,H,\alpha)\;G(N,V,L,\alpha)\;F(V,H,F_0)}
{4\,(N\!\cdot\!V)\,(N\!\cdot\!L)}
\]

加上当前实现的 Lambert 漫反射份额：

\[
f_{\text{diffuse}} =
\frac{\text{baseColor}\,(1-m)\,(1-F_{\text{view}})}{\pi}
\]

| 项 | 字典式定义 | 不算它会怎样 |
|---|---|---|
| `D`：Normal Distribution Function | 微表面中，法线恰好朝 `H` 的比例。项目使用 GGX / Trowbridge–Reitz。 | 无法把 roughness 转成合理的高光形状。 |
| `G`：Geometry / visibility | 合适的微表面也可能被邻居挡住（masking）或让入射光被遮住（shadowing）。项目使用可分离 Smith `G1(V)G1(L)`。 | 粗糙表面在掠射角容易不合理地过亮。 |
| `F`：Fresnel | 同一微表面是否真的反射；越掠射通常越接近强反射。项目用 Schlick 近似。 | 边缘高光、非金属与金属的能量分配不对。 |

### D：GGX 在算什么？

**定义：GGX 是一种“微表面法线出现频率”的分布；它有相对长的高光尾部，适合常见的粗糙反射观感。**

\[
D_{\text{GGX}}=
\frac{\alpha^2}
{\pi\left((N\!\cdot\!H)^2(\alpha^2-1)+1\right)^2}
\]

读法：当 `H` 接近 `N`，分母更小，说明大量小镜子与宏观表面大致同向；roughness 增大后，分布更宽，远离镜面方向的反射也更常出现。

### G：Smith 为什么要拆成两次 `G1`？

**定义：`G1(N·V)` 是“从观察方向看得到微表面”的比例；`G1(N·L)` 是“光从另一方向照到它”的比例。**

项目采用可分离 Smith-GGX：

\[
G=G_1(N\!\cdot\!V)\,G_1(N\!\cdot\!L)
\]

\[
G_1(x)=\frac{2x}{x+\sqrt{\alpha^2+(1-\alpha^2)x^2}}
\]

### F：Schlick 为什么只需要五次方？

**定义：Schlick 是 Fresnel 的常用近似，用较低成本描述“越斜看越像镜子”。**

\[
F = F_0 + (1-F_0)(1-V\!\cdot\!H)^5
\]

`F0` 决定正视角反射，`(1-V·H)^5` 让掠射反射快速上升。它是 PBR 镜面 BRDF 的一项；下一篇会专门讲介质界面、精确 Fresnel 和 IOR，别把这里的 Schlick 近似和玻璃折射混为同一个问题。

---

## 05｜这些公式在这个 CUDA 项目里究竟落在哪？

下面是**当前代码静态对应关系**；它描述实现，不是渲染效果证明。

| 概念 | 项目里的数据流 | 当前代码位置 |
|---|---|---|
| PBR 入口 | JSON `TYPE: "PBR"` 选择 `MaterialType::Pbr`；没写 `RGB` 时让 glTF 材质接管 baseColor。 | [`src/scene/scene_loader.cpp:81-101`](../../src/scene/scene_loader.cpp) |
| 材质槽位 | `SurfaceBinding` 保存 baseColor、normal、metallicRoughness、factor；其中 metallic-roughness 用 `G/B`。 | [`src/sceneStructs.h:11-55`](../../src/sceneStructs.h) |
| glTF 对接 | baseColor / normal / metallicRoughness 绑定为同一套运行时表；factor 随贴图相乘。 | [`src/scene/gltf_loader.cpp:254-308`](../../src/scene/gltf_loader.cpp) |
| 参数解析 | ORM 的 `G/B` 乘 factor；无贴图时退到 glTF factor 或类型默认值。 | [`src/interactions/interactions.cu:386-445`](../../src/interactions/interactions.cu) |
| `F0`、漫反射份额 | `alpha=r*r`、`F0=mix(0.04, baseColor, metallic)`、`diffuseColor=baseColor*(1-metallic)`。 | 同上，`436-445` |
| `D`、`G1`、Schlick `F` | `ggxD`、`smithG1Ggx`、`fresnelSchlickF0` 三个函数。 | [`src/interactions/interactions.cu:240-298`](../../src/interactions/interactions.cu) |
| 完整 BRDF + PDF | 计算 `diffuse + specular` 与两条 lobe 的混合 PDF。 | [`src/interactions/interactions.cu:572-649`](../../src/interactions/interactions.cu) |
| GPU 抽样 | 先按 Fresnel/metallic 给 diffuse、specular 分支抽签；GGX 分支抽半程向量 `H` 后反射。 | [`src/interactions/interactions.cu:665-851`](../../src/interactions/interactions.cu) |
| 旧 Phong | 只在 archive，明确未编译、未调用。 | [`src/interactions/legacy_phong_v1.cuh:3-25`](../../src/interactions/legacy_phong_v1.cuh) |

最核心的当前代码与公式是一一对应的：

```cpp
const float alpha = resolved.roughness * resolved.roughness;
const glm::vec3 F0 = glm::mix(glm::vec3(0.04f), resolved.baseColor,
                              resolved.metallic);

const float D = ggxD(alpha, NdotH);
const float G = smithG1Ggx(alpha, NdotV) * smithG1Ggx(alpha, NdotL);
const glm::vec3 F = fresnelSchlickF0(VdotH, F0);
const glm::vec3 specular = F * (D * G / (4.0f * NdotV * NdotL));
```

### 为什么代码不只是“把公式抄上去”？

路径追踪不能对每个方向穷举。当前实现会：

1. 依照 Fresnel 和 metallic 计算镜面分支概率 `specProb`；金属越纯，越少浪费光线去抽没有能量的漫反射分支。
2. 若抽到镜面分支，按 GGX NDF 的反 CDF 抽半程向量 `H`，再把入射方向关于 `H` 反射出去。
3. 若抽到漫反射分支，按余弦加权半球采样。
4. 最终用 `throughput = f × cosθ / pdf` 补偿“我不是均匀抽方向”带来的概率偏差。

这叫**重要性采样**：更多样本落在贡献大的方向，少在几乎没有贡献的方向浪费。GGX 的 `D` 既出现在 BRDF 也出现在对应 PDF 中，因此某些采样权重里会相消；不是它突然“没算”，而是抽样分布恰好匹配了 BRDF 的一部分。

---

## 06｜法线贴图和颜色空间，为什么也是 PBR 的一部分？

### normal map：为什么一张蓝紫色图能让表面有纹理？

**定义：法线贴图把“局部着色方向”编码为 RGB，再由 TBN 坐标系旋转到世界空间。**

它的 RGB 不是颜色。读取后先做：

\[
n_{\text{tangent}}=2\times\text{texel}-1
\]

把 `[0,1]` 还原到 `[-1,1]`。随后由切线 `T`、副切线 `B`、法线 `N` 组成局部坐标系：

\[
n_{\text{world}}=T\,n_x+B\,n_y+N\,n_z
\]

当前代码还会处理 `normalTexture.scale`、重新正交化 `T`、以及镜像 UV 的 handedness。它改变的是 BSDF 的受光/反射方向；真实三角形几何法线仍用于安全地偏移下一束光线的起点。对应 [`src/interactions/interactions.cu:448-519`](../../src/interactions/interactions.cu)。

### linear / sRGB：为什么“同一张 PNG”不能一把梭？

**定义：颜色贴图是在为人眼编码，光照计算是在做能量运算；两者不能直接混算。**

| 贴图角色 | 应如何读取 | 原因 |
|---|---|---|
| baseColor、emissive | sRGB → linear 后，再插值和参与光照 | 它们表达的是颜色/光强。 |
| normal、metallic-roughness、occlusion | 保持 linear 原值 | 它们存的是方向或数值，不是显示颜色。 |

项目在上传颜色贴图时就做 sRGB 解码，再让 GPU 的双线性采样在 linear 空间工作；normal / ORM 则原样保留。对应 [`src/scene/texture_loader.cpp:23-46`](../../src/scene/texture_loader.cpp) 与 [`src/scene/gltf_loader.cpp:254-273`](../../src/scene/gltf_loader.cpp)。这也符合 glTF 对 baseColor、normal、metallicRoughness 的编码要求。[1]

---

## 07｜这一套和工业资产管线到底怎么对上？

### 已经对齐的“共同语言”

- **glTF 2.0 metallic-roughness**：baseColor、metallic、roughness、factor、normalTexture 都有明确约定；baseColor 用 sRGB，metallic/roughness 位于 G/B 且用 linear。[1]
- **常见实时 PBR 家族**：Filament 的公开标准模型概括为 Cook–Torrance + GGX NDF + Smith-GGX + Schlick Fresnel + Lambert diffuse。[2]
- **本项目**：用 CUDA 路径追踪方式评估/抽样一套同族公式，而不是把它塞进传统 fragment shader；每个光线命中点都会解析材质，再继续散射。

### 需要诚实保留的边界

- **Phong**：仅归档；不是当前路径，也不能拿它当当前项目 feature。
- **glTF 兼容性**：本项目实现了核心 metallic-roughness 的关键槽位，但不应因此声称“完整实现 glTF 所有材质扩展”。
- **AO**：已加载/保留槽位，但当前 shading 不采样它；不能在配图里暗示 AO 已生效。
- **“工业同款”**：可以说“遵循同一类公开公式与 glTF 工作流”，不能说“等价于某商业引擎的完整材质系统”。具体 BRDF、采样、光照与后处理都会带来差异。[1]

---

## 可插入的外部图片（均未下载、未热链、未由本项目渲染）

> 发布时请自行下载/截图、裁成竖图所需比例，再在图片角标或正文保留来源。下面只给可复用来源页；不使用来路不明的搜索结果截图。

1. **BRDF 方向示意图**（放第 5 页）
   - 内容：入射方向、出射方向、法线，正好对应 `N / V / L`。
   - 来源：[Wikimedia Commons — BRDF Diagram.png](https://commons.wikimedia.org/wiki/File:BRDF_Diagram.png)
   - 作者：Meekohi；许可：**Public Domain**。
   - 建议标注：`图源：Meekohi / Wikimedia Commons（Public Domain）`。

2. **metallic 对比图占位**（放第 4 页）
   - 内容：同一模型从非金属到金属的连续对比。
   - 可复用来源：[Khronos glTF Sample Assets — Compare Metallic](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Models.md#compare-metallic)；目录列出资产为 **CC0 1.0**，信用为 Eric Chadwick / DGG。
   - 建议：从官方 Sample Viewer/资源页自行截取画布区域，不截取浏览器 UI；保留 `Khronos glTF Sample Assets / Compare Metallic / CC0` 标注。

3. **roughness 对比图占位**（放第 6 页）
   - 内容：同一金属或塑料从镜面到磨砂的连续对比。
   - 可复用来源：[Khronos glTF Sample Assets — Compare Roughness](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Models.md#compare-roughness)；目录列出资产为 **CC0 1.0**，信用为 Eric Chadwick / DGG。
   - 建议标注：`图源：Khronos glTF Sample Assets / Compare Roughness（CC0）`。

4. **normal map 对比图占位**（放第 9 页）
   - 内容：同一表面关闭/开启 normal map 的差异。
   - 可复用来源：[Khronos glTF Sample Assets — Compare Normal](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Models.md#compare-normal)；目录列出资产为 **CC0 1.0**，信用为 Eric Chadwick / DGG。
   - 建议标注：`图源：Khronos glTF Sample Assets / Compare Normal（CC0）`。

---

## 可直接放在小红书正文里的收束文案

我以前也把 PBR 理解成“给模型塞 baseColor、metallic、roughness 三张图”。真正手写进 CUDA 路径追踪器后才发现：这三个参数背后，是每个命中点都要回答的一件事——这束光该被哪一片微小镜子反射、会不会被邻居挡住、以及在这个角度究竟反射多少。

这次把项目从历史上的 Phong 归档一路拆到当前 GGX：`D` 管微表面朝向，`G` 管遮挡，`F` 管菲涅耳；metallic 决定漫反射与有色镜面反射如何交接，roughness 决定高光瓣怎样展开。它们不是几个“调出来更好看”的滑条，而是一套能落到 BRDF、PDF 和 CUDA sampling 的规则。

下一篇把反射、折射、IOR、精确 Fresnel 和全反射单独拆开讲。

`#CUDA #路径追踪 #PBR #计算机图形学`

---

## 参考与核验入口

1. [Khronos glTF 2.0 Specification — Metallic-Roughness、贴图通道与线性色彩要求](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html)
   用于核验：metallic-roughness 模型、`F0≈0.04` 的 non-metal 约定、baseColor sRGB、normal linear、metallicRoughness 的 `G=roughness / B=metallic`，以及“具体 BRDF 可因实现而变”的边界。
2. [Google Filament — Physically Based Rendering](https://google.github.io/filament/Filament.html)
   用于核验：公开的标准实时 PBR 组合为 Cook–Torrance、GGX NDF、Smith-GGX、Schlick Fresnel 与 Lambert diffuse；是“同一公式家族”的工业参考，不是本项目的逐像素对照物。
3. [Khronos glTF Sample Assets — 模型、信用与许可清单](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/Models/Models.md)
   用于核验：上方三个 Compare 资产的 CC0 来源与信用。

---

## 作者自查清单（发布前不放进正文）

- [ ] 把第 5 页 BRDF 图的 `ω_i / ω_r` 改注为这篇使用的 `L / V`，避免符号混用。
- [ ] 所有代码截图加路径与函数名；不要截出无关个人路径或 IDE 信息。
- [ ] 所有外部图保留“图源 + 许可”；不要把 CC0 资产误写成“我渲染的项目结果”。
- [ ] 提到 Phong 时保留“**归档、未编译、未调用**”三个限定词。
- [ ] 不写“完全工业级”“等同 Unreal/Unity/Blender”；只写有来源支撑的“同一类 metallic-roughness / GGX 工作流”。
