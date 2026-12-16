# MechGen · 平面连杆机构生成式设计

[English](README.md) · [算法与实验说明](docs/methods.md) · [自定义搜索示例](examples/custom_search.py)

给一套四杆机构换几根杆，让它在绕开障碍物的同时，仍然带动输出杆转过约 37.5°。你会先改哪根杆？

下面两幅图取自相同的输入角。左图的连杆穿过了橙色圆盘，右图的连杆从圆盘下方通过。浅色环表示额外要求的 2 mm 净距，浅蓝色曲线是输出杆端点的轨迹。

![四杆机构调整前后的净距对比](docs/fourbar.svg)

MechGen 提供一套四杆和两套六杆机构。你可以换运动目标、改障碍位置，也可以把自己的搜索算法接进来，在相同条件下比较各个方案。

## 先看一次完整的设计过程

准备 Python 3.10 或更高版本。下载并解压仓库，在含有 `pyproject.toml` 的目录打开终端，运行下面一行。基础算例只用 Python 标准库。

```sh
python -m mechgen demo --zh
```

打开 `runs/demo/layout.svg` 查看示意图。想知道每次尝试改了什么，可以查看 `runs/demo/result.json`。它记录了新方案从哪个方案改来、各杆的长度、净距和检查结果。发生碰撞时，还能查到哪根杆碰到了障碍物，以及当时的输入角。再次运行会替换同名输出，可以用 `--out` 指定新目录。

| 默认任务 | 初始方案 | 首个通过检查的方案 |
|---|---:|---:|
| AB、BC、CD 三根杆的长度（mm） | 30、90、70 | 27、91、65 |
| 输出杆净转角，要求 37° 至 38° | 37.52° | 37.06° |
| 全行程最小采样净距，要求至少 2 mm | −2.66 mm | 2.34 mm |

原方案的起点和终点都能避开障碍。按 0.1° 的间隔逐步检查，在输入角 **67.5°** 时首次发现 BC 杆接触圆盘。图中选择 **89.3°**，此时原方案侵入圆盘最深。调整杆长后，整个采样行程都满足净距要求。

## 换个任务

```sh
python -m mechgen demo --obstacle 80 71 --out runs/moved --zh
python -m mechgen demo --topology six-input --out runs/input --zh
python -m mechgen demo --topology six-coupler --out runs/coupler --zh
```

第一行把障碍圆心移到 (80, 71) mm。后两行采用相同运动目标，改变六杆机构中铰点 E 的连接方式。第一套把 E 装在输入杆 AB 上，第二套装在连杆 BC 上。对照两张图就能看到区别。

三个算例的 AB 杆均从 30° 转到 150°。`--target` 设定的是**输出杆在起点和终点之间的净转角**。四杆看 D 指向 C 的方向，六杆看 G 指向 F 的方向。

## 换一种搜索方法

```sh
python -m mechgen compare --limit 300
```

`grid` 优先尝试与初始杆长接近的设计。`feedback` 根据输出角误差和净距缺口，先在表现较好的设计附近继续尝试。这两个方法都不需要训练模型。

`demo` 找到第一个合格方案就停。`compare` 则让各方法继续搜索，最多初筛 300 个不同布局。结果中 `coarse` 是初筛次数，`dense` 是加密检查次数，`poses` 是累计检查的姿态数，`solutions` 是合格布局数。加密检查也需要时间，比较耗时可以再加 `--seconds 2`。

在[40 个障碍位置](docs/fourbar-sweep.csv)中，两种方法都在 24 个位置找到了可行解。比较找到首解的初筛次数，反馈搜索在 18 个位置更少、5 个位置更多、1 个位置相同。其余 16 个位置两种方法都用完了候选格点。这个结果只适用于给定的离散尺寸范围。

## 让模型学习怎样生成与修复

建议在独立虚拟环境中安装可选依赖。下面的命令会在本机用合成任务训练一套小模型，CPU 即可运行。首次安装 PyTorch 可能需要下载较大的文件。

```sh
python -m pip install ".[learn]"
python -m mechgen train --out runs/model.pt
python -m mechgen demo --model runs/model.pt --method adaptive --out runs/learned --zh
python -m mechgen compare --model runs/model.pt --limit 300
```

图网络先读取构件之间的连接关系。条件变分自编码器结合目标和障碍位置提出一组杆长。如果初筛失败，修复网络会根据接触构件、受阻角度和误差等信息建议改动。另一张网络给出修复得分。

| 方法 | 生成的布局没有通过初筛时，下一步做什么？ |
|---|---|
| `generate` | 重新生成一个布局 |
| `always` | 最多尝试 5 次修复 |
| `adaptive` | 根据得分分配 0、2 或 5 次尝试，保留少量探索机会 |

所有方法共用同一套物理检查。模型得分只影响搜索顺序与修复次数。三种构型都参与训练，不能根据这组结果推断模型对新构型的泛化能力。

## 接入自己的算法

在仓库根目录执行 `python -m pip install .` 后，可以从其他目录导入包。安装过学习模块的用户可直接运行。

```python
from mechgen import SIX_INPUT, Task, search

task = Task(target=37.5, obstacle=(82, 68))
run = search(task, SIX_INPUT, limit=500)
print(run.summary())
for solution in run.solutions:
    print(solution.proposal.lengths, solution.dense.gap_mm)
```

[随机搜索示例](examples/custom_search.py)展示了怎样提交下一组杆长并获取上一轮反馈。运行 `python examples/sweep.py` 可重新计算四杆对照表。运行 `python -m unittest discover -s tests -v` 可执行测试。

## 结果适用范围

当前版本用平面线段表示连杆，固定装配支路，检查一个圆形障碍。合格表示采样姿态下闭环、净转角和净距满足要求。采样间隙仍可能漏检，计算未覆盖连杆之间的碰撞、实体厚度、载荷、强度和制造公差。示例全部使用独立的合成尺寸。

[MIT 许可证](LICENSE) · [参与开发](CONTRIBUTING.md)
