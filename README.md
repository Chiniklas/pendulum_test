# pendulum_swingup

摆起控制仿真项目。目标是让摆从自然下垂位置摆起，并在直立位置附近保持平衡。已提供 MuJoCo 双摆模型，控制器和训练流程待实现。

## 项目结构

```text
pendulum_swingup/
├── assets/
│   └── double_pendulum.xml        # 平面双摆模型
├── src/
│   ├── pendulum_control/          # 摆起与平衡控制
│   │   ├── model.py               # 加载模型并选择驱动模式
│   │   ├── pid_control.py         # PIDController 占位
│   │   ├── lqr_control.py         # LQRController 占位
│   │   └── mpc_control.py         # MPCController 占位
│   ├── visualization/
│   │   └── visualize_motor.py     # 电机可视化类 MotorVisualizer
│   └── analysis/
│       └── plot_trajectories.py    # 电机响应和末端轨迹
├── tests/
│   ├── test_model_build.py        # 模型查看与驱动模式测试
│   └── test_pick_up_cup.py        # 草图中的抓杯测试占位
├── rl_games/                      # 预留给强化学习训练代码与配置
├── results/
│   └── 20261223_000000/           # 归档格式示例
│       └── task.yaml              # 该次运行的任务配置
├── run_sim.sh                     # 仿真启动入口
└── README.md
```

## 双摆模型

两个铰链均绕 Y 轴转动，摆在 XZ 竖直平面内运动。每根圆头扁杆仅在两端各有一个贯穿孔，孔中心距 0.5 m，杆宽 48 mm、厚 10 mm，质量为 0.10 kg。肩轴轴承固定在竖直墙板上。第二根杆末端与 1 kg 飞轮形配重刚性连接，圆盘外径 138 mm，中心通孔直径 36 mm。配重和杆属于同一 MuJoCo 刚体，整个机构只有肩、肘两个转动自由度。轨迹记录点为圆盘中心。网格、销轴、墙板、地板和灯光均内嵌在同一个 XML 中。

重力沿 −Z 轴，大小为 9.81 m/s²。两杆和圆盘使用 MuJoCo 网格凸包与地板、墙板计算接触，销轴与轴承配合由铰链约束处理。自然下垂时盘底离地约 31 mm。

肩关节的粘性阻尼系数取 0.20 N·m·s/rad，肘关节取 0.08 N·m·s/rad，阻尼力矩与关节角速度方向相反。这两个值供仿真起步使用。要匹配实机，可记录断开电机驱动后的肩、肘角度，按相同初始条件重放，拟合 XML 中对应关节的 `damping`。零关节角对应自然下垂。

初次建立环境时运行：

```bash
conda create -n pendulum_test -c conda-forge python=3.11 mujoco-python=3.17 matplotlib-base
```

## 查看模型与选择驱动模式

激活环境后，在项目根目录选择一条启动命令：

```bash
conda activate pendulum_test
./run_sim.sh --mode fully_actuated  # 肩关节和肘关节均有电机（默认）
./run_sim.sh --mode pendubot        # 肩关节有电机，肘关节被动
./run_sim.sh --mode acrobot         # 肘关节有电机，肩关节被动
```

也可以直接运行 `python tests/test_model_build.py --mode acrobot`。终端会打印所加载 XML 的绝对路径与实际阻尼。修改 XML 后，在这一版查看器中点击 Reload 即可从磁盘重新编译并保留驱动模式。双摆初始自然下垂，在查看器的 Control 面板拖动电机滑块即可施加力矩。两个关节均采用理想直接力矩电机（MuJoCo `<motor>`，`gear="1"`），控制输入单位为 N·m，限幅为 ±15 N·m。例如 `data.ctrl[i] = 1.0` 向第 i 个启用的电机发送 +1 N·m。重力和粘性阻尼由仿真器单独计算。

三种模式共用同一份 XML。脚本在编译模型前移除当前模式用不到的电机，两个铰链始终可自由转动。可用以下命令验证各模式下的关节驱动力矩：

```bash
python -m unittest discover -s tests -p test_model_build.py
```

## 绘制电机与末端轨迹

在已激活的环境中运行：

```bash
python src/analysis/plot_trajectories.py --mode fully_actuated
python src/analysis/plot_trajectories.py --mode acrobot --duration 5 --initial-deg 20 -10 --torques 0.3
```

脚本独立运行一次仿真，默认从肩角 30°、肘角 −15° 静止释放，零力矩运行 8 秒。左侧显示所选模式各电机的关节角、角速度和驱动力矩，右侧显示电机轴心与配重中心的 XZ 轨迹；圆点标记起点。肩轴固定时，轨迹为一个点。

`--torques` 按启用的电机顺序指定恒定力矩（N·m），双驱动时先肩后肘。默认图片保存至 `results/<时间戳>/trajectories.png`。可用 `--output` 指定 PNG 路径。

## 结果归档

每次运行使用一个独立的 `results/YYYYMMDD_HHMMSS/` 目录。`task.yaml` 保存本次运行使用的任务配置，日志、轨迹和图表可放在同一目录下。仓库中的 `20261223_000000/` 是格式示例。
