# AnyTO 多重打靶实验

[49 条大任务和 Webster 的耗时、质量与局部解对照](RESULTS.md)

在仓库根目录运行。先用当前 Python 环境构建原生 SQP 和 HPIPM 接口。已有构建时可以跳过第一行。

```bash
./scripts/anyto.sh build-ocp
./anyto_shooting/run.sh g1/all4_front360
./anyto_shooting/run.sh l2/F2F_right360 --verbose
./anyto_shooting/run.sh raw g1/stand2handstand --group-steps --out outputs/anyto_shooting/grouped
./anyto_shooting/run.sh fixed webster
./anyto_shooting/run.sh suite
```

## 默认流程

单条任务从原始任务定义生成初值，求解过程不读 IPOPT 解。后端固定为原生 SQP + HPIPM。共用配置中仍有 `ipopt.*` 参数名。自动流程的输出根目录为 `outputs/anyto_shooting/auto`，可用 `--out PATH` 隔离实验。

成功时终端 JSON 的 `trajectory` 指向 250 Hz 的 `dense.npz`。未通过时命令返回非零退出码，`accepted=false` 且 `trajectory=null`。请先检查 `<out>/<robot>/<id>/pipeline.json`。其中包含每次尝试的状态、用时和拒绝原因。`solve_s` 是全部 NLP 调用的累计墙钟秒数，`total_s` 还包括建模、编译、导出和筛选。单条重跑覆盖对应汇总。`suite` 以独立进程遍历[历史大任务清单](../anyto/LARGE_RESULTS.csv)，跳过版本、迭代上限和正则化预测设置都一致的已存档任务，包括失败项。首次使用或更换参数时建议采用独立的输出目录。

### 网格与求解

1. 普通动作首先尝试原区间数的 50%。支撑相至少保留 5 个区间，飞行相至少 6 个且每整圈至少 8 个，均不超过原区间数。保留所有相位、时间范围、非均匀采样规则、接触切换、冲量和目标。每区间有两个控制周期。QP 分解将相邻的两个周期分组，校正步在同一线性系统上复用分解。
2. 先在打靶节点求解，暂不激活区间内部检查点。这个阶段只生成初值。然后传递原始变量与可映射的乘子，每个控制周期中心增加一次逆动力学检查。浮基残差分量的无量纲上限从原始 0.55 收紧至 0.08。对有穿透的区间和碰撞对补充检查，必要时再解一次。
3. 累计转角绝对值超过 540° 的任务首轮用 90% 网格。初始弹道缩短，起跳前和落地后分摊少量转角。为寻找初值，前两次 SQP 暂时将力矩、速度和电机包络的约束边界分别乘以 1.45、1.12。**只有恢复全部原始电机约束后的第三次求解可以通过验收**。该路径使用 0.075 的浮基残差分量上限。
4. 求解收敛但密集检查未通过时，普通动作加密到 80%，大转角动作加密至原网格。按新节点时刻推进状态和指令，传递接触力、冲量、转角和相位时间。每区间检查 4 次逆动力学，残差分量上限为 0.072。对疑似碰撞的分量在每个相关区间检查 7 个时刻，最多再更新两次碰撞集合。
5. 求解失败时用 80% 网格从头重试。重试收敛后仍需通过密集检查，必要时再从 80% 网格加密到完整网格。普通镜像降维问题若末次违反量大于 0.1，则改走原有的自适应区间增补流程。这个分支可从收敛的粗网格解继续到完整网格并一次激活全部内部动力学检查点。

`--max-iter` 默认 700，是每次调用的名义上限。普通流程初值、路径求解和碰撞更新各以 245、240、100 为上限。大转角流程各以 135、135、320 为上限。加密修复限 160 次，后续碰撞更新各限 75 次。自适应分支可能续算，最终完整网格限 180 次。初值允许较宽的停止容差。普通路径、大转角最终阶段与加密修复要求原始违反量不超过 $10^{-5}$，可接受解允许对偶误差至 0.05。内层使用一次原始对偶步。实验选项 `--predict-shift` 启用 `sqp.predict_shift`，连续两次需要正则化后尝试以上次偏移量的三分之一开始，定期恢复零偏移并在收敛附近关闭预测。默认关闭，避免改变非凸问题的迭代路径。

### 验收与输出

先检查求解器成功或可接受退出以及最终违反量，再对导出数据逐项检查。筛选不要求复现 IPOPT 位姿，`close` 仅供事后对照。

| 检查项 | 通过条件 |
|---|---|
| 最终变量和约束的最大违反量 | ≤ 0.00001 |
| 250 Hz 力矩比、速度比、电机包络比 | 均 ≤ 1 |
| AnyTO 的浮基残差指标 | ≤ 0.10 |
| 环境和自碰撞间隙指标 | 均 ≥ -0.01 |
| 法向力、摩擦锥超出量 | ≥ -1 N、≤ 1 N |

密集检查沿用 AnyTO 的逆动力学和间隙指标。允许少量穿透，无法据此保证连续时间全程可行或闭环执行成功。不同目标值需要在相同离散模型上复核。

各次尝试的产物在 `<out>/<mesh>/<robot>/<id>/`，其中 `mesh` 取 `shooting`、`restart`、`repair`、`adaptive` 或 `direct`。

- `result.json` 记录 SQP 调用、最终目标、检查点设置、耗时和 250 Hz 检查。
- `stage*.npz` 保存各次求解的初值和终值。中间阶段可能尚未满足完整约束。
- `trajectory.npz` 沿用 AnyFlip 相位字段。`dense.npz` 保存按本模型推进的姿态、速度、力矩和接触力。播放时请直接读取 `dense.npz`，AnyFlip 默认采样器采用另一套积分规则。

## 单独运行各方案

```bash
./anyto_shooting/run.sh raw g1/all4_front360
./anyto_shooting/run.sh raw g1/all4_front360 --fast --out outputs/anyto_shooting/fast
./anyto_shooting/run.sh raw g1/all4_front360 --grid-scale 0.75 --out outputs/anyto_shooting/other
./anyto_shooting/run.sh raw g1/all4_front360 --condense --out outputs/anyto_shooting/condensed
```

`raw` 默认使用完整网格与逐步分解，输出在 `outputs/anyto_shooting/results`。加 `--fast` 单测粗网格，批测时加 `--max-iter 700`。单独运行时请自行检查质量。加 `--condense` 从每对控制中的第一步直接计算内部状态，把其边界改写为路径约束。每对控制的输入、内部物理条件和第二步的连续性等式都保留。设完整变量为 $x=L(y)$，$P=\partial L/\partial y$，原约束雅可比为 $J$。消元后保留行的雅可比为 $J_rP$。用内部状态伴随量恢复被消去的连续性乘子后，拉格朗日 Hessian 为 $P^T H P$。同一迭代点的稀疏导数可以共用，但每次更换乘子仍重新计算曲率。

## 状态、指令和离散动力学

[flow.py](flow.py) 定义一步推进和缺口约束。[transcription.py](transcription.py) 为每个控制周期设置独立的打靶节点，调用原生 SQP 的 HPIPM 后端。复用 AnyTO 的物理模块、符号导数、初值和自适应检查策略。原 AnyTO 默认转录仍可单独运行。

保留相位时长 $T_p$ 和原任务的非均匀网格权重 $w_i$。每个原区间分成两个长度为 $h=T_pw_i/2$ 的控制周期。每个周期都有独立的 $q_k,v_k$。状态还包含上次的加速度和接触力指令。当前指令给出新的加速度和力设定值。把执行器力矩作为受逆动力学等式约束的代数量。这里采用加速度控制，力矩由物理模型约束，没有做力矩输入的 ABA 前向仿真。

$$
x_k=(q_k,v_k,a_k,f_k),\qquad
u_k=(a_k^*, f_k^*),\qquad
j_k=\frac{a_k^*-a_k}{h},\quad
r_k=\frac{f_k^*-f_k}{h}.
$$

一个控制周期内保持 $j_k,r_k$ 常值。下一周期的加速度和力记忆直接引用本次指令，省去两个复制等式。相位切换由原任务指定连续关系和冲量。零接触的飞行相位没有接触力输入。

$$
\begin{aligned}
v^+ &= v_k + h(a_k+a_k^*)/2, \\
d &= h v_k + h^2(2a_k+a_k^*)/6, \\
d_\omega &\leftarrow d_\omega + h^2 (\omega_k\times\omega^+)/12, \\
q^+ &= \operatorname{integrate}(q_k,d), \\
x^+ &= (q^+,v^+,a_k^*,f_k^*).
\end{aligned}
$$

旋转修正只对浮基生效。镜像降维时在完整物理空间推进，再投影到独立坐标。单步函数只读本步状态、指令和时间。下一节点位姿、速度只出现在缺口约束

$$
q_{k+1}-q^+=0,\qquad (v_{k+1}-v^+)/s_v=0.
$$

同一相位内偶数和奇数节点分别存放在 `Q, Vs, As, F` 与 `Qm, Vms, Ams, Fm`。后者是独立打靶节点。每一步均有独立缺口，第二步从奇数节点出发。区间检查、加密初始化和密集导出通过依次执行到指定采样时刻得到。

## 物理问题与近似

原始 `MotionSpec` 提供所有物理参数和权重。每个打靶节点计算

$$
M(q_k)a_k+b(q_k,v_k)-\sum_c J_c(q_k)^T f_{c,k}=S^T\tau_k .
$$

保留浮基平衡、驱动力矩、速度和电机包络，接触点几何、速度、摩擦锥、冲量，飞行阶段的动量检查，以及环境和自碰撞间隙、相位时长、旋转目标和首末端条件。沿用原任务的软约束、掩码与自适应加密机制。节点可行不保证整个连续时间区间可行。

沿用原来的姿态、速度、用力、力矩、对称性、收腿、空中角动量、平滑性等代价。原来的三点积分权重用于**代价和累计旋转量**。加加速度代价改为对两个常值控制的平方积分，继续使用原来的无量纲缩放和 Huber 函数。设 $A$ 为归一化加速度，$H=T_pw_i/T_c$，则传给原平滑代价的能量为

$$
E_j=\frac{2}{H}\left(\lVert A_{2i+1}-A_{2i}\rVert^2+
                           \lVert A_{2i+2}-A_{2i+1}\rVert^2\right).
$$

新的离散可行集和原来的 Hermite–Simpson 网格存在差异。两套控制参数化在采样点之间的状态和力一般不同，原始目标值不能单独作为优劣判断。命令变化率恒定也不意味着力矩或真实接触力由低层控制器精确实现。

## 对照与复核

需要本地存档 `outputs/anyto/large/<robot>/<id>/ipopt/`，含原始分阶段 NPZ、结果 JSON 和轨迹。支持用 `--reference` 改目录，原存档生成流程见 [原生 SQP 实验](../anyto/STRUCTURED.md)。存档只用于对照，打靶求解不读取 IPOPT 的终值。

```bash
./anyto_shooting/run.sh compare g1/all4_front360 --pipeline
./anyto_shooting/run.sh compare suite --pipeline --csv outputs/anyto_shooting/summary.csv
./anyto_shooting/run.sh report anyto_shooting/CONTINUATION.csv
./anyto_shooting/run.sh verify g1/all4_front360
./anyto_shooting/run.sh verify g1/all4_back360_twist180 --reverse --max-iter 240
./anyto_shooting/run.sh fixed webster --reference outputs/anyto/large/fixed16
python -m unittest tests.test_anyto_shooting
```

`compare --pipeline` 统计全部尝试的耗时。去掉 `--pipeline` 可对照 `raw` 的单次结果。`--results PATH` 指定输出根目录。

`compare` 重建两边各自采用的网格和原始变量，验证代价、违反量、导出轨迹和 250 Hz 采样。根部位移、旋转和关节角 RMSE 按相位内对应节点计算，旋转距离消除四元数符号影响，另报最大相位时差。粗网格解用打靶推进到原网格相位分数，仅比较物理轨迹。节点数相同时，将打靶解映射到存档 IPOPT 网格，仅重建网格相关辅助变量，得到 `grid_cost` 和 `grid_violation`。这一步没有重优化。

`verify` 读取完整网格 `raw` 的结果，是单独的诊断实验。在存档 IPOPT 网格上用打靶解作初值，运行原转录的 SQP + HPIPM，再独立计算代价和最大违反量。结果保存在 `verify.json` 与 `verify.npz`，不会替代打靶轨迹或计入打靶加速比。

`verify --reverse` 用存档 IPOPT 解初始化同一条动作的打靶网格，复用校正步的 QP 分解，并以 $10^{-4}$ 起始障碍参数求解。只用来诊断模型表达能力和局部解，输出文件前缀为 `verify_reverse`。

`--group-steps` 在 QP 分解时将奇数节点与随后的偶数节点归入同一阶段。打靶节点、控制步长、代价和约束都不变。浮点分解顺序有变化，非凸问题的收敛路径可能不同。
