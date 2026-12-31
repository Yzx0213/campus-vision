# 校园视迹 · campus-vision

计算机视觉课程选题 5，校园跨摄像头行人检测与轨迹分析系统。本项目提供 B10.1 Web 演示与纠错合并版 **v1.1.12 · R4.7** 的源码、测试与使用说明。

系统从两路视频中检测和跟踪行人，结合外观、时间和空间证据关联轨迹。使用者可以同步回放、核对候选、修正漏检或误配，再查看区域人数、停留时长和导出结果。项目还提供检测、跟踪和跨镜检索的评测代码。匿名编号只在当前任务内有效。

[模块与技术说明](docs/技术说明.md) · [完整安装版操作指南](docs/操作指南.md) · [文件范围和数据使用](docs/文件范围.md)

## 运行方式

GitHub 页面用于浏览和下载源码。运行原系统需要启动 Python 服务。打开仓库网址不会启动 Web 服务或显卡推理。

| 使用场景 | 打开方式 | 可用范围 |
| --- | --- | --- |
| 阅读、修改、测试 | 克隆本仓库 | 可以查看算法、前后端与测试代码，启动空任务页面 |
| 课堂双镜演示 | 在已获授权的 R4.7 完整安装目录运行 `01_Start_Web.cmd` | 从已有任务回放、核对、纠错、导出 |
| 分析新的双路视频 | 完整安装版接入对应的 09 运行资源和 CUDA 环境 | 在「分析任务」中选择两路视频，配置分析时段和机位关系 |

仓库不包含课程视频、SCOUT 帧与标注、模型权重、已生成的实验页面、盲审答案或个人操作记录。单独克隆后没有可播放的历史任务，旧版诊断、实验和盲审页面也需要另行取得的授权材料。

## 在 Windows 上预览空任务界面

使用 Python 3.12，在仓库根目录的 PowerShell 中运行以下命令。单独使用 18047 端口，以便和完整安装版同时使用。

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\packaging\tools\requirements-replay.txt
.\.venv\Scripts\python.exe .\CV_Project\scripts\launch_course.py --port 18047
```

启动器会打开浏览器。默认预览地址是 [本机 18047](http://127.0.0.1:18047/)，端口被占用时按终端显示的地址访问。按 Ctrl+C 停止，或在同一目录的另一个终端运行以下命令。

```powershell
.\.venv\Scripts\python.exe .\CV_Project\scripts\launch_course.py --stop
```

启动成功后，`/api/health` 应可访问，`/api/runs` 的任务列表为空，`/api/b101/status` 中的 `ready` 为 `false`。后者表示没有接入推理资源。预览依赖只覆盖 Web 回放所需的库。

## 目录

| 目录 | 内容 |
| --- | --- |
| [CV_Project/web](CV_Project/web) | FastAPI 接口、页面模板、样式、回放和纠错交互 |
| [CV_Project/scripts](CV_Project/scripts) | 本机启动、推理入口、评测和页面生成脚本 |
| [CV_Project/src](CV_Project/src) | 检测、跟踪、重识别、几何、评测、统计和隐私处理 |
| [engine/outputs/Campus_B10_1/code](engine/outputs/Campus_B10_1/code) | B10.1 双镜引擎、质量控制、实验与页面模板。保留原目录以便程序按相对路径导入 |
| [CV_Project/tests](CV_Project/tests) | 单元与集成测试。部分测试依赖完整安装版 |
| [packaging](packaging) | 完整交付包的启动脚本、环境安装和校验工具源码。原包清单和运行文件未随仓库提供 |

## 运行不依赖样片的回放测试

在已配置预览依赖的仓库根目录执行。完整模型测试另需项目依赖及指定资源，参见 [文件范围和数据使用](docs/文件范围.md)。

```powershell
Push-Location .\CV_Project
..\.venv\Scripts\python.exe -B -m unittest tests.test_replay_tracks tests.test_visible_trails
Pop-Location
```

## R4.7 的界面变化

- 「配对概览」将双向候选合为一行，输入任一侧编号均可查找。
- 「查看匹配依据」展示支持和反对该配对的证据。「优先核对」单列疑点，全部候选仍可查看。
- 对疑似同镜换人、断轨和重复框提供复核提示。查看提示不会写入人工结论。

本版本从 R4.6 更新了六个前端脚本。完整安装版和源码仓库分开维护。提交修改前检查暂存内容，避免误传本机生成的文件。
