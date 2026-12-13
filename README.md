# Pic2Mesh · 把照片变成可旋转的 3D 模型

纯浏览器实现的照片三维重建网页应用，包含两种重建模式：

| 模式 | 输入 | 算法 | 输出 |
| --- | --- | --- | --- |
| **单张照片** | 1 张图片 | Depth Anything V2 单目深度估计 → 2.5D 网格 | 带纹理的浮雕式 3D 模型 |
| **多角度重建** | 2–36 张环绕照片 | **SfM + MVS**（参考 COLMAP 流程） | 相机位姿、稀疏点云、稠密三角网格 |

所有推理与计算都在浏览器本地完成，照片不会上传到任何服务器。
多角度模式不需要安装 COLMAP、OpenCV、CUDA 或任何本地服务。

- **无需构建**：原生 ES Module，改完代码刷新页面即可。
- **无需安装依赖**：`js/core/*.js` 零第三方库，不依赖 DOM，可直接在 Node 中运行和测试。
- **可离线**：单图深度模型随项目打包在 `models/`，默认完全离线推理。

---

## 一、快速开始

双击项目根目录的 `start.bat` 即可。它会：

1. 在 `127.0.0.1:8000` 启动本地 HTTP 服务；
2. 自动用默认浏览器打开 <http://localhost:8000/index.html>；
3. 关闭弹出的 “Pic2Mesh Server” 窗口即可停止服务。

> **请始终通过 `start.bat` 以 HTTP 方式打开。** 多角度模式使用 ES Module，
> 直接双击 `index.html`（`file://`）时浏览器会阻止模块加载；
> 单图模式在 `file://` 下也可能因 WebGPU / 本地模型读取限制而回退在线下载。
> 若 8000 端口被占用，请先关闭占用该端口的程序，或修改 `start.bat` 中的端口号。

**环境要求**

- 浏览器：Chrome / Edge 等现代浏览器。单图模式优先使用 WebGPU，不支持时自动回退 WASM。
- 运行网页本身不需要 Node、Python 或任何第三方包。
- Node 18+ 与 Python 3.9+（numpy、Pillow）仅在运行测试脚本和生成合成数据时需要。

---

## 二、使用说明

### 2.1 单张照片

1. 选择或拖入一张照片（也支持 `Ctrl+V` 粘贴）。
2. 页面自动估计深度并生成 3D 浮雕模型。
3. 可调节**深度强度 / 网格精度 / 平滑**，或勾选「反转深度」。
4. 鼠标拖拽旋转、滚轮缩放、右键平移；可切换线框 / 点云 / 原色显示。
5. 点击「导出 GLB」保存模型。

### 2.2 多角度重建

1. 顶部切换到 **「多角度重建」**。
2. 选择 **同一物体** 的多张照片（支持多选、拖拽、粘贴）。
   建议 **12–36 张**，相邻照片重叠 **70% 以上**，围绕物体转一圈。
3. 点击 **「开始多角度重建」**，状态区依次显示：
   - 特征提取 / 图像对匹配 / 相机定位 / 光束法平差（SfM）
   - 平面扫描深度图 / 左右一致性检查 / IMLS 或 TSDF 稠密重建 / 网格后处理（MVS）
4. 完成后可以：
   - 鼠标拖拽旋转、滚轮缩放、右键平移；
   - 切换 **线框 / 点云 / 原色（无光照）**；
   - 切换显示 **相机视锥 / 稀疏点云**；
   - **导出 GLB**（带顶点颜色的三角网格）。

### 2.3 拍摄建议

- 手机/相机保持 **同一焦距**（不要中途变焦），关闭美颜、人像虚化和 HDR 合成。
- 光线均匀，避免强烈反光、透明或纯白/纯黑无纹理表面。
- 物体尽量占画面 40% 以上；背景有纹理更好，但不要有大量重复图案。
- 按顺序拍摄，文件名排序后保持顺序；相邻照片不要跳拍太远。
- 运动模糊、失焦会显著降低匹配成功率。

### 2.4 参数

| 参数 | 说明 |
| --- | --- |
| 匹配窗口 | 每张照片与前后 N 张匹配。顺序拍摄时 2–4 足够；无序照片可调大 |
| 稠密重建精度 | 快速 / 标准 / 精细。精度越高越慢，体素网格分别为 128 / 128 / 160 |
| 生成稠密网格 | 取消后只运行 SfM，输出相机与稀疏点云 |
| 显示相机 / 稀疏点 | 可视化开关，不影响重建结果 |

---

## 三、项目结构

```
Turn-pictures-into-models/
├── index.html              网页 UI + Three.js 渲染 + 单图深度重建（单文件应用）
├── start.bat               Windows 一键启动本地服务（端口 8000）
├── package.json            仅用于 Node 测试（"type": "module"），网页不需要
├── .env.example            可选环境变量模板（不会被自动加载）
├── js/core/                浏览器端 SfM + MVS 核心算法（零第三方依赖）
│   ├── mathx.js            矩阵/四元数/Jacobi 特征分解/SVD/LM 等数学工具
│   ├── image.js            RGBA 缩放、灰度、Census、EXIF 焦距解析
│   ├── orb.js              ORB 特征提取（FAST + Harris + 旋转 BRIEF）与匹配
│   ├── geometry.js         本质矩阵 RANSAC、位姿恢复、三角化、PnP、位姿/点 LM
│   ├── sfm.js              增量式 SfM：匹配 → 轨迹 → 初始像对 → PnP 定位 → BA
│   ├── mvs.js              稠密 MVS：平面扫描 → 左右一致性 → IMLS / TSDF → 网格
│   ├── imls.js             IMLS-Splatting：点云 → SDF + 纹理场 → 网格（默认）
│   └── meshing.js          Marching Tetrahedra、Taubin 平滑、法线、连通域过滤
├── models/                 单图模式的 Depth Anything V2 ONNX 模型（约 73 MB）
├── server/                 可选的旧版 TripoSR 本地推理服务（网页不使用）
└── tests/                  合成数据与数值/浏览器端到端测试
```

---

## 四、算法说明

### 4.1 SfM（Structure-from-Motion）

参考 COLMAP 的增量式重建流程，全部用 JavaScript 实现：

```
图像
 └─ ORB 特征：FAST-9 角点 → Harris 评分与 NMS → 金字塔分配
               → 灰度质心方向 → 旋转 BRIEF-256 描述子
 └─ 特征匹配：Hamming 距离 + Lowe 比值 + 双向交叉验证
 └─ 几何验证：归一化 8 点法本质矩阵 RANSAC（双随机种子取最优）
 └─ 特征轨迹：并查集合并匹配；同一张图的多个候选观测保留，
               三角化时用一致性组合挑选正确观测
 └─ 初始像对：选择三角化点数最多的像对，要求足够基线与夹角
 └─ 增量定位：
       · PnP RANSAC（6 点 DLT）
       · 两视图相对位姿 + 基线尺度 λ 解析投票（强约束）
       · 多邻居“相机中心射线交会”（消除平面镜面歧义）
       · 注册前与最强像对的旋转/基线方向一致性校验
 └─ 三角化新轨迹 → 相机/三维点交替 LM 优化（近似 bundle adjustment）
 └─ 相机一致性剪枝：观测点过少或重投影误差异常偏大的相机剔除
```

输出的相机位姿位于任意尺度的 SfM 世界坐标系（初始像对基线归一化为 1），稀疏点云带 RGB 颜色。

### 4.2 MVS（Multi-View Stereo）

多视角稠密重建提供 **IMLS** 与 **TSDF** 两种算法，前段流程共用：

```
每个参考视图（快速/标准 16 个，精细 24 个，超出则均匀抽样）
 └─ 选邻域视图（共享稀疏点最多 + 视角差 < 72°）
 └─ 平面扫描（inverse depth 采样，64–80 层）
       · Census 5×5 + 灰度差光度代价
       · 多个邻域视图取最小的两个代价平均（抗遮挡）
       · 抛物线亚像素深度精化 + 3×3 中值滤波
 └─ 左右一致性：把深度点投影到最优邻域，比较深度差（>6% 剔除）
```

再按所选算法完成表面重建。

**IMLS-Splatting（默认）**，参考 ACM TOG 2025：

```
 └─ 深度图反投影为带法向/颜色的稠密点云
 └─ splatting-based IMLS：把带符号平面距离、颜色“泼溅”到影响半径内的
    网格顶点，得到连续 SDF 与纹理场
 └─ background SDF 把未观测区域填为正距离，将开放表面闭合为水密表面
 └─ Marching Tetrahedra 提取网格，顶点颜色来自纹理场
 └─ coarse-to-fine：在提取表面上重采样点云并提升分辨率，
    可选多视图光度/Census 一致性沿法向精化点位置
 └─ 剔除不可见/无支撑面片 → 连通域过滤 → Taubin 平滑 → 法线平滑
```

**TSDF 融合（可选）**：

```
 └─ 从稀疏点鲁棒包围盒建立等距体素场
 └─ 窄带内加权平均 TSDF 与颜色
 └─ 未观测体素由多视图前/后投票决定内外，掩码向外膨胀闭合小空洞
 └─ Marching Tetrahedra 提取三角网格
 └─ 一次 Laplacian 平滑 + 逐顶点法线 + 顶点颜色
```

| 算法 | 原理 | 特点 |
| --- | --- | --- |
| **IMLS**（默认） | 点云 splatting 出连续 SDF 与纹理场，coarse-to-fine | 表面更平滑、更易闭合，适合大多数物体 |
| **TSDF** | 窄带加权 TSDF + 颜色融合 | 经典流程，速度快，便于对比或回退 |

两种算法都输出带顶点颜色的三角网格，`stats.method` 会标明实际使用的方法。
代码中通过 `reconstructDense(sfm, { quality, method })` 选择：`method: 'imls'`（默认）
或 `method: 'tsdf'`；测试脚本用第二个参数指定，例如 `node tests/run_test.mjs standard tsdf`。

### 4.3 坐标与导出

- SfM 世界的尺度是任意的（初始像对基线为 1）。
- 相机视锥、稀疏点、稠密网格都在同一坐标系中显示。
- 导出 GLB 时保留顶点颜色；网格使用顶点色（glTF 的 `COLOR_0`）而非纹理图，
  导入 Blender 后可在材质中看到颜色，但不会生成 UV 贴图。
- 导出会应用页面中的视角对齐旋转，保证模型方向与页面一致。
- 视图自动取景/重置只影响相机，不改变模型坐标。

---

## 五、性能与限制

在开发机上用 36 张 480×360 合成视角实测，两种稠密算法对比（标准档）：

| 指标 | IMLS（默认） | TSDF |
| --- | --- | --- |
| SfM 耗时 | 约 7.4 s | 约 7.4 s |
| 注册相机 | 30 / 36 | 30 / 36 |
| 稀疏点 | 1,965 个 | 1,965 个 |
| 稠密重建耗时 | 约 9.5 s | 约 7.1 s |
| 稠密网格 | 82,202 顶点 / 158,161 三角面 | 130,661 顶点 / 247,578 三角面 |

合成数据精度：

- 相机中心误差平均约 **1.30%** 场景半径，旋转误差平均约 **0.99°**；
- 稀疏点到真实表面距离中位数约 **0.014**；
- IMLS 网格顶点误差中位数约 **0.012**，p90 约 **0.030**，p99 约 **0.050**；
- TSDF 网格顶点误差中位数约 **0.015**，p90 约 **0.040**，p99 约 **0.102**。

真实照片的耗时随分辨率、照片数量和精度档位增长；网页会自动把长边缩放到约 240 px 再参与 MVS，总像素量随照片数量线性增长，建议不超过 40 张。

**已知限制**

- 成功率取决于照片质量：纯色/透明/镜面/严重反光物体、大面积重复纹理
  （瓷砖、棋盘格）、重叠不足或物体过小都可能失败。
- 算法会主动剔除与整体模型不一致的相机；状态区的“相机”数量小于上传照片数属正常现象。
- MVS 只重建 **可见表面**，完全未拍到的背面不会凭空补全。
- 这是纯 CPU JavaScript 实现，速度和鲁棒性不及 CUDA/COLMAP，但胜在免安装、可离线、隐私安全。

---

## 六、常见问题

**1. 多角度重建提示「没有找到可靠的图像对应关系」**
相邻照片重叠不足或纹理太少。增加照片数量/重叠度，避免纯色背景；
可把“匹配窗口”调到 3–4。

**2. 相机数量明显少于照片数**
部分照片与整体模型不一致（重叠不足、模糊、重复纹理），会被自动剪枝。
换掉这些照片，或增加拍摄数量。

**3. 稠密网格有孔洞/缺失**
增加照片数量和环绕角度，或把稠密精度调到「精细」；
透明/反光表面无法可靠重建。

**4. 导出 GLB 后颜色不对/没有贴图**
网格使用顶点颜色，不是纹理贴图。在 Blender 中导入 glTF 2.0 后材质会使用顶点色；
不要用 OBJ 工作流导入。

**5. 页面打不开 / 多角度模式没有反应**
请双击 `start.bat` 打开；`file://` 下 ES Module 与本地模型读取都会受限。
若窗口一闪而过，通常是端口 8000 被占用，或系统未安装 Python。

**6. iPhone 的 HEIC 照片无法读取**
部分浏览器不能解码 HEIC。请先转换为 JPEG（保留 EXIF 更有利于估计焦距）。

**7. 单张模式很慢**
首次需要初始化 ONNX 推理引擎。支持 WebGPU 的 Chrome/Edge 通常 3–10 秒；
不支持时回退 WASM，首次可能 1–3 分钟。

---

## 七、测试

需要 Node（测试脚本）和 Python + numpy + Pillow（生成合成数据）。

```bash
# 1. 生成 36 个已知相机位姿的合成视角（输出 tests/synthetic/，已被 .gitignore 忽略）
python -I tests/gen_synthetic.py

# 2. PnP / 三角化几何单元测试
node tests/geometry_test.mjs

# 3. SfM + MVS 数值精度测试（默认 standard + imls，写出 recon.ply）
node tests/run_test.mjs standard imls

#    也可选择快速档或经典 TSDF 路径
node tests/run_test.mjs fast imls
node tests/run_test.mjs high tsdf

# 4. 把重建网格渲染成多角度预览（可选）
python -I tests/render_ply.py

# 5. 无头 Edge 端到端测试（Windows，自动上传 36 张图并截图）
node tests/browser_test.mjs

# 6. 单张模式的浏览器启动检查（加载本地深度模型）
node tests/browser_test.mjs --single

# 7. npm 快捷方式（等价于 node tests/run_test.mjs）
npm run test:sfm
```

> `browser_test.mjs` 使用硬编码的 Edge 路径
> `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`，
> 并占用 8123（HTTP）与 9223（CDP）端口；其他系统需自行修改脚本。

---

## 八、可选：TripoSR 本地服务

`server/` 是旧版单图重建服务的残留，网页不再调用，可保留或删除。
如需体验 TripoSR：

```bash
pip install -r server/requirements.txt
pip install -e /path/to/TripoSR     # 官方仓库，提供 tsr 包
python server/triposr_server.py     # 127.0.0.1:7861
```

首次运行会从 HuggingFace 下载 `stabilityai/TripoSR` 权重（约 1.7 GB）；
国内网络可先设置 `HF_ENDPOINT=https://hf-mirror.com`。

`.env.example` 中整理了 `HF_ENDPOINT`、`HF_HOME`、`TORCH_HOME`、
`CUDA_VISIBLE_DEVICES` 等可选变量。项目**没有 `.env` 自动加载机制**，
请在 PowerShell / cmd / bash 中显式设置。

---

## 九、技术栈

- [Three.js](https://threejs.org/) r169 —— WebGL 渲染、OrbitControls、GLTFExporter
- 单张模式：[Transformers.js](https://github.com/huggingface/transformers.js) v3 +
  ONNX Runtime Web + Depth Anything V2 Small
- 多角度模式：自研纯 JavaScript SfM / MVS
  （ORB、本质矩阵 RANSAC、PnP、LM、Census 平面扫描、IMLS/TSDF、Marching Tetrahedra）
- 无构建步骤、无打包器；`js/core` 不依赖 DOM，可在浏览器与 Node 中复用

---

## 十、隐私

- 多角度模式：图像处理、特征提取、SfM、MVS 全部在浏览器本地完成。
- 单张模式：深度模型默认从项目 `models/` 本地加载；仅在缺失时才回退到
  HuggingFace / hf-mirror 在线下载。
- 页面不会把照片上传到任何服务器。

---

## 十一、许可

本项目未附带开源许可证文件；如需分发或商用，请先确认代码与模型
（Depth Anything V2、TripoSR、Three.js）各自的许可条款。
