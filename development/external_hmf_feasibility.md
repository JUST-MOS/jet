# 外部 HMF 接入 JET forecast：核查与 API 草案

日期：2026-11-30。核查基线：`gravity2:/home/chenzhao/worksoftware/jet/`，分支 `feature/cluster-spectroz-comparison`，提交 `ac5fe56`。本文件保留实施前的研究与设计记录；下文“尚未实现”等表述描述当时的基线状态。当前接口见 [接口说明](../docs/external_hmf.md)。未运行 Aletheia forecast。

## 已确认的选择

1. 外部计算环境导出 NPZ；JET 运行时读取数据，不增加 Aletheia、Colossus 或模型反序列化依赖。
2. 数据覆盖 fiducial 和所有 Fisher 差分点。
3. 保留原积分网格；Aletheia emulator 窗口外由外部程序显式采用 Fiorilli fitting formula 补齐，保存逐网格公式权重。
4. 2026-11-30 用户确认：独立计算脚本、配置和数据存放于 `gravity2:/home/chenzhao/JUST/jet_fisher_forecast/`；JET 库源码/API/测试仍在原项目目录；图片可保存于本地 `cluster-forecast-results/`。
5. Aletheia 使用 `mnu=0.00 eV`，直接沿用已有 `mnu=0.06 eV` 结果；用户明确同意本阶段忽略该差异，无需为统一中微子质量重跑。元数据保留实际参数。
6. 本阶段暂不做 SSC 对比，新增比较使用 `include_ssc=False`。

## 核查结论与证据边界

| 对象 | 可核实事实 | 尚未核实的部分 |
| --- | --- | --- |
| 用户指定 GitLab 仓库 | 作者论文与 PyPI 均指向该仓库 | clone、raw、API 返回 Anubis 反机器人页面，正常浏览器访问超时；无法确定当前 main 的完整文件树或提交 |
| 官方 AletheiaCosmo 1.1.0 | wheel、sdist、官方 Sphinx API/source 文档均包含 HMF emulator | 没有实际加载其权重或计算数值 |
| Fiorilli fitting formula | 论文给出公式和标定；Colossus 1.4.0 官方源码有 `modelFiorilli26` | Aletheia 1.1.0 发布包及文档未发现完整可调用公式类；不能据此断言 GitLab main 也没有 |

因此，**emulator 的公开实现已确认；“两者都在该 GitLab 仓库中”目前无法确认**。外部数据路线可使用 Aletheia 产生 emulator、Colossus 产生公式预测，不要求两个计算器来自同一个包。

核对过的 wheel：`aletheiacosmo-1.1.0-py3-none-any.whl`；SHA256：`954f1bfc043f19b0898a058afc278462e3200d8247930c2b41116af2a6b596e7`。来源：[官方 PyPI 1.1.0](https://pypi.org/project/AletheiaCosmo/1.1.0/)。其源码中虽提到 `HMF_Fiorilli25`，只有 docstring 引用，不能将其作为可导入类。

## 两种 HMF 的科学含义

[Evolution mapping III，arXiv v1](https://arxiv.org/html/2511.16730v1) §2.4 式(11–12)给出

\[
f(\nu)=A_0\nu(A\nu^a+B\nu^b)e^{-C\nu^2},\qquad
\frac{dn}{d\ln M}=\frac{\bar\rho}{M}f(\nu)\frac{d\ln\nu}{d\ln M}.
\]

非普适性通过在 `nu=1` 处的有效谱斜率及近期结构形成历史积分进入。§4、Table 5 和 Appendix A 分别提供不同过密度与是否包含非束缚粒子的标定。连续过密度插值与直接标定并非同等精度；固定 M200m 应使用相应标定，不必先做过密度插值。

[Aletheia HMF，arXiv v1](https://arxiv.org/html/2609.10665v1) §3.1 式(9)将主体 GP 与形成历史响应 GP 相乘组合；§3.3 使用剔除非束缚粒子的 Rockstar M200m。Fig.3 所示有效域是随 sigma12 变化的 nu 窗口，不能替换成整个外接矩形。

论文报告的典型精度属于其验证域，并不保证整个 `10^12–10^16 Msun/h` 网格或 Fisher 导数精度。用公式补齐保持数值完整，不等同于验证补齐区域的物理精度。两者共享标定背景，彼此吻合也不构成完全独立的验证。

## 外部软件的具体接口与限制

### AletheiaCosmo 1.1.0

官方接口：[API 文档](https://aletheia-46606f.pages.mpcdf.de/api_reference.html)、[对应源码页面](https://aletheia-46606f.pages.mpcdf.de/_modules/aletheiacosmo/AletheiaEmu.html)。

- `AletheiaEmu.get_fnu(nu, cospar, z)` 返回无量纲 multiplicity。
- `AletheiaEmu.nM_dlogM(M, cospar, z)` 返回 **dn/dlnM**；名称中的 log 不是以 10 为底。输入质量是 Msun，输出数密度是共动 Mpc^-3；一次接受一个红移和一组质量。
- `Cosmology.mass_to_nu(..., inverse=True)` 与 `nu_range_at(sigma12)` 可用于建立质量有效域。
- `sigma12` 范围为 `[0.2, 1.0]`；谱形限制是投影到 Planck 协方差本征方向后的 ±5 sigma 范围，不能用 JET 八维参数盒代替。
- `create_cosmo_dict`、`Cosmology` 的 CAMB 初始化和 `GrowthCalculator` 都固定无质量中微子。传入自造的 `omega_nu` 字段不会使公开实现获得有质量中微子支持。
- 顶层依赖声明包括 NumPy、SciPy、CAMB、scikit-learn~=1.7.2、appdirs、skops；构造对象还加载 P(k) 及 HMF 共六个远程模型文件。当前远程 jet 环境缺少 skops、appdirs 和 aletheiacosmo。

简单把包目录加入 `sys.path` 无法消除这些依赖。读取 `.skops` 权重重写推断是另一项移植工程，也无法天然支持任意 HMF 包；本次已选择的 NPZ 路线不需要它。

### Fiorilli fitting formula

[Colossus 官方文档](https://bdiemer.bitbucket.io/colossus/lss_mass_function.html#lss.mass_function.modelFiorilli26)和 1.4.0 发布源码包含 `modelFiorilli26(..., include_unbound=False)`。外部导出时可通过公共 `massFunction` 包装器设置 `model="fiorilli26"`、`mdef="200m"`、`q_out="dndlnM"`、`include_unbound=False`。

这条路线是可用实现候选，尚未做数值验证。导出前必须使线性功率谱、增长、振幅定义及 halo 定义一致；直接混用 Colossus 默认谱与 Aletheia CAMB 谱会混入额外差异。官方源码使用更高精度参数，不能拿论文表格的舍入系数要求逐位一致。

## 单位与宇宙学约定

外部数据统一为 JET 约定：`mass` 为 Msun/h、`dndlnM` 为 (h/Mpc)^3、自然对数质量间隔、共动密度、M200m。外部计算器自行完成适配，JET 不猜测单位。

对 Aletheia，每个宇宙学样本用它自己的 h 转换：

```python
mass_msun = mass_jet / h
phi_jet = phi_mpc3 / h**3
```

H0 为自由参数时，两个转换都必须逐差分点重算。若外部包输出 `dn/dlog10M`，则先除以 `ln(10)`；若输出 `dn/dM`，则乘以该输出坐标下的质量。Aletheia 的 `nM_dlogM` 已经是 `dn/dlnM`，不再添加 ln(10)。

JET 的 `Omegacb` 包括 baryon+CDM；Aletheia 的物理 `omega_c=(Omegacb-Omegab)*h**2`，`omega_b=Omegab*h**2`。sigma8 指定时由外部计算器匹配相同的总物质 z=0 sigma8，不能把数值直接当 sigma12。

用户已明确接受本阶段忽略 `mnu=0.06 eV` 与 `mnu=0.00 eV` 的差异：Aletheia 按其公开实现使用零质量中微子，已有 JET/其他模型结果保持 `mnu=0.06 eV`，无需在零质量下重跑。此约定取代先前“所有模型统一为 mnu=0”的建议。请求与结果元数据同时保留参考宇宙学及外部程序实际计算参数，将参考请求的 0.06 到 Aletheia 的 0.00 显式记为用户接受的近似，不把两种参数伪记为完全相同。通用 NPZ 接口仍可保存其他外部包的非零中微子质量结果。

## 最小 API 草案（尚未实现）

只需一个请求导出函数、一个数据读取器和 `ClusterForecast` 的一个可选参数；不做包注册系统，不在 forecast 里识别任意外部包名。

```python
write_hmf_request(
    "hmf_request.npz",
    fiducial,
    steps,
    z=z,
    mass=mass,
    bounds=bounds,
)

# Run an independent producer in the external environment.
hmf = ExternalHMF.from_npz("aletheia_completed.npz")
model = ClusterForecast(inputs, z, wz, mass, wm, hmf=hmf)
result = run_cluster_forecast(model, fiducial, steps, scales)
```

这里的 `write_hmf_request`、`ExternalHMF` 和构造参数 `hmf=` 都是拟议新增项。`hmf_model="hybrid"/"castro23"` 的现有用法保留；外部对象与显式内置模型选择同时提供时应报错，避免含糊优先级。

流程是 **JET 导出请求 → 任意外部程序填充 HMF → JET 读取结果运行 forecast**。外部程序只需读写 NumPy 数组，不必导入 JET，也不必实现 JET 的对象协议。

请求文件保存完整宇宙学（含固定参数）、自由坐标约定、所有去重后的宇宙学差分点，以及确切 z/mass 积分节点。与 HMF 无关的 MOR 差分点复用同一宇宙学行。采用现有五点差分规则：内部为 ±1/±2，靠边界为单侧 0…4；请求生成与正式求导必须共享同一组 stencil 生成逻辑。

保留用户原来选择的 `Omega_m/sigma8` 或 `Omegacb/As` 坐标，**不要为查外部表而先强制经过内置 emulator 的转换及参数盒检查**。外部生产者须记录每一行实际使用的原生参数和振幅求解方法，防止名义 sigma8 相同而实际输入不同。

### NPZ 最少字段

| 字段 | 形状/类型 | 含义 |
| --- | --- | --- |
| `schema_version` | 标量整数 | 首版 1 |
| `request_id` | Unicode 标量 | 基于坐标名、全部宇宙学行、z/mass 节点及 schema 的内容摘要 |
| `parameter_names` | `(n_cosmo,)` Unicode | 实际宇宙学坐标名称，包含固定参数 |
| `cosmologies` | `(n_samples,n_cosmo)` | fiducial 与去重后的差分点 |
| `sample_id` | `(n_samples,)` 整数 | 请求与结果一一对应 |
| `z`, `mass` | 一维浮点数组 | 确切积分节点；mass 使用 Msun/h |
| `dndlnM` | `(n_samples,n_z,n_mass)` | 已补齐的最终 HMF，有限且非负 |
| `metadata_json` | Unicode 标量 | 来源/版本、原生参数、单位、mass definition、粒子/子晕处理、matter field、有效域和补齐策略 |

已选择的 emulator+formula 混合文件还必须包括：

- `formula_weight`：`(n_z,n_mass)`，在整个宇宙学差分集合内固定，值在 `[0,1]`；对每个样本广播，等价于保存逐网格权重。
- `formula_component`：`(n_samples,n_z,n_mass)`，保存 `weight * phi_formula`，用于实际公式贡献积分。
- `emulator_valid`：`(n_samples,n_z,n_mass)` 布尔数组，保留各原始 emulator 的有效域信息。
- `formula_extrapolation_mask`：同样大小，显式标记超出所采用公式已验证范围的单元；公式“可计算”不应被写成“已验证”。

元数据由 Unicode JSON 保存，禁止 object 数组；读取使用 `np.load(..., allow_pickle=False)`。包版本、权重或系数版本必须记录。公式输出可以使用相同 schema，令权重为 1；纯 emulator 结果只有完整覆盖请求网格才可独立运行。

### 混合、有效域与 Fisher 导数

外部生产者先遍历所有宇宙学样本，求每个固定 z 的共同 emulator 有效质量区间。在共同区间内的边界附近用平滑权重衔接，窗口外采用纯公式。补齐低质量和高质量两端，不能只处理高质量端。

权重及衔接区间必须在整个差分 stencil 内固定。可以复用 JET 当前 quintic smoothstep 的思想，但衔接必须完全位于共同有效域内；没有共同有效域则明确报错，不把“全公式”冒充 emulator。GP 只在其合法节点求值，不能先对越界输入预测再乘零权重。

`phi = (1-weight)*phi_emulator + weight*phi_formula`。每个观测箱实际公式计数贡献是对 `selection * formula_component * dlnM * dV` 的积分；对混合后的 phi 再乘 weight 不是同一量。

表读取器只匹配请求过的宇宙学行及积分节点，不做宇宙学插值、近邻替代或自动外推。浮点匹配至多允许 round-trip 级误差，不得把两个差分点合并。改变 cosmology、步长、需要的边界 stencil 或积分节点后重新导出对应数据。改变纯 MOR 参数或其步长通常可继续复用相同 HMF 行。

## JET 中必须解除的现有耦合

核对位置：`jet/inference/cluster.py` 的 `cosmology_vector`（第 12 行）、`forecast_hmf`（242）、`ClusterForecast.__init__`（354 附近）、`predict`（393 附近）；以及 `jet/inference/fisher.py:numerical_jacobian`（第 7 行）。行号仅对应本次基线。

1. `ClusterForecast` 当前初始化就查询内置 HMF 支持域；外部表应使用自己的固定节点和有效域。
2. 外部表的查询基于目标宇宙学原始坐标，不能被内置八维训练盒误拒绝。背景几何仍做物理合法性检查；需要 sigma8→As 的其他统计量分别处理。
3. Aletheia 已自己处理结构形成历史；外部导出的目标 HMF 不再经过 JET `spectral_equivalence` 辅助宇宙学，否则会改变其物理含义。
4. 当前尾部 nuisance 以 JET 的固定 upper 和 Castro23 tail_component 定义。外部表不能继承这些参数语义。首版遇到非零 tail nuisance 应报错；如以后支持，另明确其参考阈值和对应组件。
5. `predict` 的默认 formula/fallback 诊断需读取外部来源和实际组件，不能伪填 JET 的 mask 来绕过现有装配。
6. `run_cluster_forecast` 的五点 Fisher、selection、积分和均值压缩可复用；现有代码边界并不需要重写统计方法。

## SSC 的边界

用户已明确本阶段暂不做 SSC 对比。新增比较使用 `include_ssc=False` 的计数+压缩透镜质量；已有 SSC 结果保留。外部 HMF 不自动提供 halo bias、线性 Pcb 或 SSC 背景协方差。

若开启 SSC，应显式沿用某个已声明的 bias/P(k) 近似，或另行提供数据；不得称为 Aletheia 自洽 SSC。JET 现有 SSC 的独立参数盒和 equivalence 限制也不会因替换 HMF 自动解除。没有独立数据预算时不顺带扩展更多文件协议。

## 实施前后需要的验证

- 请求覆盖精确匹配现有中央/单侧 stencil，MOR 行正确复用；缺行、坐标不同或步长变化明确报错。
- 单位转换独立检查，尤其 H0 导数同时包含质量与密度的 h 因子；ln/log10 不混用。
- 外部的公式、emulator+公式在统一质量定义和谱约定下与各自原生调用逐点对照；中微子质量采用上述用户接受的近似，不新增 0.06/0.00 差异比较或已有结果重跑。
- 组件积分满足总量分解；保持固定权重时比较 step 0.5/1/1.5 及积分加密后的 Jacobian/Fisher。
- 默认内置模型回归保持；外部 NPZ 路径不导入 Aletheia/Colossus/sklearn/skops。

本次完成了文献与发布源码核查、远程接口检查和 API 草案，没有安装任何包、加载 GP 权重、提交作业或产生新的科学 forecast 数值。当前未决的是 GitLab main 的实际内容、emulator 权重可访问性及谱的一致化验证；不是通用 NPZ 接口可行性的阻塞。中微子质量差异与 SSC 对比按用户明确要求暂不开展。

## 接口实施记录（2026-11-30）

- 本文移至 `development/`；`docs/external_hmf.md` 仅记录已实现接口与格式。
- 新增 `write_hmf_request`、`ExternalHMF.from_npz` 和 `ClusterForecast(hmf=...)`；共享五点 stencil，按原坐标精确查询，不做内置幅度转换、训练盒检查或 spectral equivalence。
- 强制完整来源、实际原生参数、单位、有效域/补齐及近似声明；保存参考/实际中微子质量，不重标已有结果。外部 SSC 和非零内置 tail nuisance 明确拒绝。
- 混合表检查固定权重、共同有效节点和实际公式组件；支持纯公式与完整覆盖的纯 emulator 表。
- 外部接口测试12项、31个subtests通过；全量550 passed、19 skipped、40个subtests，Ruff与空白检查通过；内置两模型、普通/SE路径的数据、Jacobian、Fisher和协方差逐位回归通过。
- 独立合成生产者、请求/结果和验收输出位于 `/home/chenzhao/JUST/jet_fisher_forecast/`。这些仅验证接口，未安装/运行 Aletheia 或 Colossus，也没有新增实际科学 forecast 或 SSC 比较。

独立合成验收：步长0.5/1.5及红移/质量积分加密通过，最大白化Jacobian差异约7.6e-8；这不是Aletheia/Fiorilli原生数值精度验证。中央/上下边界单侧差分与旧实现逐位一致。
