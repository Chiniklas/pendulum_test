# pendulum_swingup

摆起控制仿真项目。目标是让摆从自然下垂位置摆起，并在直立位置附近保持平衡。提供 MuJoCo 双摆模型、关节角 PID 闭环与每轮仿真的配置和轨迹归档。

## 项目结构

```text
pendulum_swingup/
├── assets/
│   └── double_pendulum.xml        # 平面双摆模型
├── src/
│   ├── pendulum_control/          # 摆起与平衡控制
│   │   ├── model.py               # 加载模型并选择驱动模式
│   │   ├── config/                # 每种控制方法一份 task.yaml，内含三种驱动模式
│   │   ├── pid_control.py         # 主动关节的角度 PID
│   │   ├── energy_shaping_control.py  # 能量整形控制器占位
│   │   ├── lqr_control.py         # 轨迹优化与 TVLQR 摆起
│   │   └── mpc_control.py         # 带力矩约束的滚动时域 MPC
│   ├── visualization/
│   │   └── visualize_motor.py     # 电机可视化类 MotorVisualizer
│   └── analysis/
│       └── plot_trajectories.py    # 电机响应和末端轨迹
├── tests/
│   ├── test_controller.py         # 运行一轮并保存分析
│   ├── test_model_build.py        # 模型查看与驱动模式测试
│   └── test_pick_up_cup.py        # 草图中的抓杯测试占位
├── rl_games/                      # 预留给强化学习训练代码与配置
├── results/
│   └── <时间戳>/                  # 每次调用创建一个目录
│       └── <驱动模式>/            # 该模式的 task.yaml、轨迹、分析图和 GIF
├── run_sim.sh                     # 仿真启动入口
└── README.md
```

## 双摆模型

两个铰链均绕 Y 轴转动，摆在 XZ 竖直平面内运动。每根圆头扁杆仅在两端各有一个贯穿孔，孔中心距 0.5 m，杆宽 48 mm、厚 10 mm，质量为 0.10 kg。肩轴轴承固定在竖直墙板上。第二根杆末端与 1 kg 飞轮形配重刚性连接，圆盘外径 138 mm，中心通孔直径 36 mm。配重和杆属于同一 MuJoCo 刚体，整个机构只有肩、肘两个转动自由度。轨迹记录点为圆盘中心。网格、销轴、墙板、地板和灯光均内嵌在同一个 XML 中。

重力沿 −Z 轴，大小为 9.81 m/s²。两杆和圆盘使用 MuJoCo 网格凸包与地板、墙板计算接触，销轴与轴承配合由铰链约束处理。自然下垂时盘底离地约 31 mm。

肩关节的粘性阻尼系数取 0.20 N·m·s/rad，肘关节取 0.08 N·m·s/rad，阻尼力矩与关节角速度方向相反。这两个值供仿真起步使用。要匹配实机，可记录断开电机驱动后的肩、肘角度，按相同初始条件重放，拟合 XML 中对应关节的 `damping`。零关节角对应自然下垂。

初次建立环境时运行：

```bash
conda create -n pendulum_test -c conda-forge python=3.11 mujoco-python=3.17 matplotlib-base pyyaml pillow scipy
conda run -n pendulum_test python -m pip install casadi
```

## 关节电机装配

主动关节的电机采用圆柱壳体和输出轴。肩电机壳体固定在墙侧，肘电机壳体固定在上杆，输出轴分别随对应的被驱动杆运动。切换驱动模式会移除被动关节的电机质量和几何。两端外侧的 52 mm 垫片用于清楚显示装配关系。

几何参照达妙 DM-J4340-2EC V1.0 的 57 mm 外径、53.3 mm 长度和约 362 g 整机质量。壳体和轴分别近似分配 342 g 和 20 g，MuJoCo 按均匀圆柱计算各自惯量。电机外观参数仅用于装配及刚体质量建模，关节力矩由下述控制配置决定。[达妙使用说明书，第 8 页](https://doc.switch-science.com/media/files/60198374-4f15-47e7-87ff-dbc539d61d72.pdf#page=9)

## 查看模型与选择驱动模式

激活环境后，在项目根目录选择一条启动命令：

```bash
conda activate pendulum_test
./run_sim.sh --mode fully_actuated  # 肩关节和肘关节均有电机（默认）
./run_sim.sh --mode pendubot        # 肩关节有电机，肘关节被动
./run_sim.sh --mode acrobot         # 肘关节有电机，肩关节被动
```

也可以直接运行 `python tests/test_model_build.py --mode acrobot`。终端会打印所加载 XML 的绝对路径与实际阻尼。修改 XML 后，在这一版查看器中点击 Reload 即可从磁盘重新编译并保留驱动模式。双摆初始自然下垂，在查看器的 Control 面板拖动电机滑块即可施加力矩。两个关节均采用理想直接力矩电机（MuJoCo `<motor>`，`gear="1"`），控制输入单位为 N·m。单独打开 XML 或省略 `--controller` 时，手动查看器沿用 ±15 N·m 的滑块范围。查看器可加 `--controller pid|lqr|mpc|energy_shaping` 使用对应仿真限幅。例如 `data.ctrl[i] = 1.0` 向第 i 个启用的电机发送 +1 N·m。重力和粘性阻尼由仿真器单独计算。

三种模式共用同一份 XML。脚本在编译模型前移除当前模式用不到的电机，两个铰链始终可自由转动。可用以下命令验证各模式下的关节驱动力矩：

```bash
python -m unittest discover -s tests -p test_model_build.py
```

## 运行一轮控制测试

在项目根目录执行：

```bash
conda activate pendulum_test
python tests/test_controller.py  # 默认 PID + fully_actuated
python tests/test_controller.py --controller lqr --mode all -headless
python tests/test_controller.py --controller mpc --mode all -headless
python tests/test_controller.py --controller pid --mode pendubot
python tests/test_controller.py --controller pid --mode acrobot
python tests/test_controller.py --mode all -headless  # 同一轮测试三种驱动模式
```

默认打开 MuJoCo 原生窗口。指定单一模式时仅运行该模式。`--mode all` 依次运行三种模式，窗口自动切换，最后一个窗口保留至手动关闭。批量运行时加 `-headless`，仍会生成完整分析和 GIF。

每个 `src/pendulum_control/config/<控制器>/task.yaml` 含有三个独立的驱动模式字典。角度顺序为肩、肘。PID 默认从 [30°, −15°] 静止释放，直立参考为 [180°, 0°]，时长为 8 s。PID 对主动关节的最短角误差做比例和积分反馈，对实测关节速度做微分反馈。每轮重置积分器。当前增益为仿真初值，可在 PID 配置中分别调整。

| 控制方法 | 当前实验 | 每台主动电机的输出限幅 |
|---|---|---|
| `pid` | 关节角 PID 闭环 | 无，实际仿真输出也不裁剪 |
| `lqr` | 受限摆起轨迹 + TVLQR 全程反馈，末段直立平衡 | ±5 N·m |
| `mpc` | 受限摆起轨迹 + 滚动时域 MPC，末段直立平衡 | ±5 N·m |
| `energy_shaping` | 控制律占位，运行执行器限幅检查 | ±5 N·m |

LQR 从同一初始状态开始摆起。前 6 s 的参考轨迹由 CasADi/IPOPT 用 Hermite–Simpson 配点法求解，前馈预留 4% 的反馈力矩余量。各模式按自身质量、惯量、关节阻尼和主动轴规划。控制器以仿真步长沿参考轨迹反向求解离散 Riccati 递推，实际输入为前馈力矩加状态反馈，最后 2 s 使用直立平衡点增益。归档 CSV 中的 `*_feedforward_nm`、`*_requested_nm`、`*_applied_nm` 分别是前馈、反馈合成后的请求和实际电机输出。改变起点、时长或限幅可能需要调整配点数和初始轨迹猜测。

MPC 与 TVLQR 共用前 6 s 的摆起参考轨迹。MPC 每 10 ms 根据实际角度和角速度预测未来 20 步（0.20 s），通过有界最小二乘同时优化这一窗口内各主动关节的力矩。每个预测步都受 ±5 N·m 限制。仿真只施加第一步的力矩，保持 10 ms 后重新求解。末端代价来自参考轨迹上的 Riccati 递推；摆起完成后继续在线优化以保持直立。预测步数和控制间隔分别由 MPC 的 `task.yaml` 中的 `horizon_steps` 和 `control_interval_s` 指定。

限幅检查对各主动关节发出 0.25 s 的 +8 N·m 指令，随后置零。实验类型和输入均写入当轮配置。被动关节没有电机指令。可运行 `python -m unittest discover -s tests -v` 验证模型和力矩行为。

每次调用创建一个 `results/YYYYMMDD_HHMMSS_ffffff/`。该轮实际运行的每种驱动模式各有一个同名子目录，保存下表中的文件。终端会打印每个子目录的路径。

| 文件 | 内容 |
|---|---|
| `task.yaml` | 本次控制器、驱动模式、有效参数、实验类型、起始状态、时长和步长 |
| `trace.csv` | 时间、两个关节的实际角度和速度、主动关节请求和实际力矩、电机轴心与配重中心的 XZ 坐标 |
| `simulation.gif` | 从本轮记录的真实关节姿态渲染的 20 fps 动画 |
| `trajectories.png` | 本轮电机响应和末端路径 |
| `joint_tracking.png` | 各闭环实验的实际角度与直立参考；TVLQR 和 MPC 另画出摆起参考轨迹 |

可用 `python src/analysis/generate_gif.py results/<时间戳>` 从该轮配置与 CSV 重新生成动画。

## 绘制电机与末端轨迹

在已激活的环境中运行：

```bash
python src/analysis/plot_trajectories.py --mode fully_actuated
python src/analysis/plot_trajectories.py --mode acrobot --duration 5 --initial-deg 20 -10 --torques 0.3
```

脚本独立运行一次仿真，默认从肩角 30°、肘角 −15° 静止释放，零力矩运行 8 秒。左侧显示所选模式各电机的关节角、角速度和驱动力矩，右侧显示电机轴心与配重中心的 XZ 轨迹；圆点标记起点。肩轴固定时，轨迹为一个点。

`--torques` 按启用的电机顺序指定恒定力矩（N·m），双驱动时先肩后肘。默认图片保存至 `results/<时间戳>/trajectories.png`。可用 `--output` 指定 PNG 路径。

## 结果归档

控制器测试的归档路径为 `results/<时间戳>/<驱动模式>/`。例如，默认运行的配置保存在 `results/<时间戳>/fully_actuated/task.yaml`。
