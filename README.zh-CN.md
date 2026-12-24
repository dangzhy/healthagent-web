# HealthAgent Web

一个面向个人健康管理的中文多智能体 Web 原型。用户可以把“这周总是熬夜，想改善睡眠，但晚上还要上课”这样的自述，和手环记录、体检指标、医生文本一起交给系统，选择专项分析、生成综合报告，或在同一会话里追问。

[研究概览](README.md) · [实验设计](research/PROTOCOL.md) · [复现结果](research/RESULTS.md)

**定位：课程与研究演示，适合本机单用户使用。** 输出未经临床验证，不用于诊断、处方或治疗决策。请使用随附的虚构样例，不要在共享服务上输入个人健康信息。

## 快速启动

使用 Python 3.12，在 Windows PowerShell 中运行：

```powershell
git clone https://github.com/dangzhy/healthagent-web.git
cd healthagent-web
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:MOCK_MODE = "1"
.\.venv\Scripts\python.exe -m streamlit run chat_app.py --server.address 127.0.0.1
```

浏览器打开终端显示的本地地址，通常是 <http://127.0.0.1:8501>。已有本地仓库可跳过克隆步骤。macOS / Linux 使用 `.venv/bin/python` 和 `export MOCK_MODE=1`。将入口换成 `app.py` 可启动原始表单版。

### 用一个案例体验三种任务

1. 在左侧新建会话，点击「载入示例数据」。虚构用户“小林”的资料包括自述、7 天手环记录、体检数据、医嘱样例和模拟动作反馈。
2. 选择「饮食」并发送，查看专项智能体如何咨询知识专家、生成小节并提交审核。
3. 输入「给我全面报告」，查看各专项、指标表、一周计划和运行记录，下载 Markdown 报告。
4. 继续问「那我还能喝奶茶吗」，观察系统如何复用上轮报告。可从历史会话恢复上下文。

长期自述请填在「添加健康数据」的基础信息表单中。它会作为共享输入传给各专项；聊天框用于当轮任务或追问，不会自动把每句话写入长期自述。

### 演示一次局部重算

在同一会话载入样例，生成全面报告；再通过「添加健康数据」更新医生文本为「下次沟通时带上记录 B」，重新生成全面报告。展开执行记录：预问诊应重跑，其他四个专项复用草稿。修改「近期状态自述」再运行，所有当轮活跃专项都应重跑。每轮都会重新调度并审核。

旧消息仍可查看，但更新资料后不会被拼进新的追问上下文。只有对话版在当前内存会话保留草稿，恢复会话后第一次重算从头开始。表单版始终全量执行。

## 数据与能力边界

| 来源 | 对话版处理方式 | 限制 |
| --- | --- | --- |
| 基础信息与自述 | 用户目标、偏好、限制和主观感受进入共享画像 | 可不上传文件。换用户时请新建会话 |
| [手环 CSV](data/sample_wearable.csv) | 按日期汇总睡眠、步数、静息心率、血氧等 | 建议每日一行，按样例填列。部分缺列会被编码为 0，不能当作实测值 |
| [体检指标](data/sample_exam.json) | 接收 JSON、TXT 和含文本层的 PDF，提取部分指标 | 没有图片 OCR；请核对字段、单位和提取结果 |
| 医生文本 | 从用户提供的文字中整理已有记录、复查事项和限制 | 不能验证来源，不能据此自行调整用药 |
| 动作视频 | 可选 OpenCV 和带 `mp.solutions.pose` 的 MediaPipe，采样帧并估算关节角度 | 基础安装不含姿态依赖。对话版未能分析时不接纳新视频；示例与表单版使用模拟结果 |

## 协作流程

```mermaid
flowchart TD
    Input["表单自述 / 文件 / 医生文本"] --> Profile["会话共享输入 SystemInputs"]
    Prompt["用户问题或任务选择"] --> Route{"意图路由"}
    Profile --> Route
    Route -->|full| Coord["解析自述和构建画像，按需分发"]
    Route -->|single| Expert["解析自述，咨询知识专家"]
    Coord --> Check{"本轮专项输入是否变化？"}
    Check -->|首次或变化| Agents["饮食 / 运动 / 睡眠 / 生活习惯 / 医疗预问诊"]
    Check -->|未变化| Draft["复用专项草稿"]
    Draft --> Review
    Expert --> Agents
    Agents --> Review["综合报告或专项小节审核"]
    Review --> Memory["会话和最近报告"]
    Route -->|chat| Fresh{"报告需要更新？"}
    Fresh -->|是| Coord
    Fresh -->|否| Follow["利用当前版本的上下文回答追问"]
    Memory --> Follow
```

数据解析、总控、五个专项、安全审核和知识专家共 **9 个角色**，按任务选择执行。综合报告依次调用相关专项，定向分析另有专家咨询步骤。轻量追问不经过完整报告审核。流程面板展示路由理由和执行事件。

## 运行模式与隐私

- **离线演示**：`MOCK_MODE=1` 或缺少 `DEEPSEEK_API_KEY` 时使用规则和模板，不调用真实大模型。演示输出不能作为模型实验结果。
- **模型模式**：在本机通过安全的环境变量管理方式配置 `DEEPSEEK_API_KEY`，取消 `MOCK_MODE=1` 后重启应用。代码通过 OpenAI 兼容客户端调用 DeepSeek，可能产生费用。问题、档案、自述、提取结果和上下文可能发送到第三方。仅在确认授权且已脱敏后使用。模型异常可能触发本地回退。
- **本地存储**：`outputs/` 包含明文会话、报告、历史和日志。程序没有账号隔离或访问控制，请勿直接部署到公网。关闭应用后，可按需在本地清理该目录。
- **版本控制**：`data/` 仅跟踪三份虚构示例；不要用个人数据覆盖它们。密钥、上传文件、报告、运行输出、虚拟环境均不应进入 Git。每次提交前检查 `git diff --cached`。

## 验证与开发

在项目根目录运行：

```powershell
$env:MOCK_MODE = "1"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/test_chat_flow.py
.\.venv\Scripts\python.exe scripts/run_experiments.py --skip-llm
```

前两条测试命令检查文件解析、存储、路由、专家咨询、完整报告与会话恢复。损坏文件测试会故意触发恢复警告。实验脚本会在 `outputs/experiment/` 写入实验结果，并生成本地报告历史。去掉 `--skip-llm` 时，脚本将尝试启用在线调用。

| 入口 | 内容 |
| --- | --- |
| [需求说明](REQUIREMENTS.md) | 原始产品目标、角色职责、输入输出、样例与开发优先级 |
| [架构说明](ARCHITECTURE.md) | 数据契约、调度、接口及会话管理 |
| [core](core/) | 会话、模型适配、意图路由和任务流水线 |
| [agents](agents/) | 各角色的提示、规则、执行和回退实现 |
| [utils](utils/) | 文件解析、报告导出与本地存储 |
| [scripts](scripts/) 和 [tests](tests/) | 对话验证、实验脚本和单元测试 |

后续优先处理缺失数据与实测零值的区分、追问路径的审核覆盖，以及多人使用前的授权、存储隔离和删除机制。
