# HealthAgent Web 架构与接口

> [原始需求](REQUIREMENTS.md)描述产品目标。本文档列出核心接口和调度方式，字段以 [core/schemas.py](core/schemas.py) 为准。启动与测试见 [README](README.md)。

## 1. 技术决策（已锁定）

- 前端：**Streamlit**。主入口 `chat_app.py` 使用对话和任务选择控件，另保留 `app.py` 表单版。
- LLM：**DeepSeek**（deepseek-chat；安全审核 Agent 可用 deepseek-reasoner），key 从环境变量 `DEEPSEEK_API_KEY` 读取
- **双模式**：`MOCK_MODE=1` 环境变量或 key 缺失时自动进入 mock 模式——每个 Agent 必须内置基于规则+模板的 mock 输出，保证断网可完整演示
- 存储：JSON 文件（`outputs/history.json`），不用 SQLite
- 视频分析：样例和表单版使用模拟反馈。对话版文件上传需要可用的 OpenCV 和 MediaPipe Pose；无法识别时提示用户，不将模拟结果当作上传数据。
- 体检报告：pdfplumber 提取 PDF 文本，再由 `DataParserAgent.parse_exam_text` 用正则抽取指标。可直接读取 JSON 和 TXT，尚未接入图片 OCR。

## 2. 主要模块

```
healthagent-web/
├── README.md  requirements.txt  app.py  chat_app.py  ui_helpers.py
├── agents/
│   ├── __init__.py  base.py                   # BaseAgent：name/emoji/run()/mock_run()
│   ├── coordinator_agent.py                   # 总控：build_profile() / dispatch() / compose_report()
│   ├── data_parser_agent.py  diet_agent.py  exercise_agent.py
│   ├── sleep_agent.py  lifestyle_agent.py  preconsult_agent.py
│   ├── knowledge_expert_agent.py              # 专项分析使用的知识顾问
│   └── safety_agent.py                        # review(report) -> (safe_report, changes:list[str])
├── core/
│   ├── __init__.py  router.py  session.py
│   ├── llm.py            # chat(messages, model="deepseek-chat", json_mode=False) -> str；MOCK_MODE 时抛 MockModeActive 由 agent 捕获走 mock_run；全局 CALL_COUNT
│   ├── schemas.py        # 所有 dataclass（见第3节）
│   └── pipeline.py       # run_pipeline(inputs: SystemInputs, ui_callback) -> FinalReport
├── utils/
│   ├── __init__.py  file_parser.py            # parse_wearable_csv(f)->WearableData; parse_exam_pdf(f)->str; parse_video(f)->VideoAnalysis
│   ├── report_generator.py                    # render_markdown(FinalReport)->str
│   └── storage.py                             # save_record(FinalReport); load_history()->list[dict]
├── data/                 # sample_wearable.csv  sample_exam.json  sample_user_profile.json（用REQUIREMENTS.md第八节示例用户）
├── outputs/reports/      # 生成的报告 md
└── tests/  scripts/      # 单元测试、对话验证及实验脚本
```

## 3. 数据契约（core/schemas.py，字段名不得改）

```python
@dataclass
class UserProfile:        # 表单字段见 REQUIREMENTS.md 三.1
    nickname:str; age:int; gender:str; height_cm:float; weight_kg:float
    goals:list[str]; exercise_level:str; diet_preference:list[str]
    allergies:list[str]=field(default_factory=list); medical_history:str=""; medication:str=""

@dataclass
class UserStatement:      # 自述结构化结果（data_parser 产出）
    raw:str; sleep_feeling:str=""; symptoms:list[str]=field(default_factory=list)
    exercise_habit:str=""; diet_habits:list[str]=field(default_factory=list)
    stress:str=""; goal:str=""; constraints:list[str]=field(default_factory=list)

@dataclass
class WearableData:       # 近7天聚合
    days:int; avg_sleep_hours:float; avg_deep_sleep_hours:float; avg_steps:int
    resting_heart_rate:int; rhr_trend:str; avg_blood_oxygen:float; wakeups_per_night:float
    daily:list[dict]=field(default_factory=list)   # 逐日原始行

@dataclass
class ExamData:
    bmi:float|None=None; blood_pressure:str=""; fasting_glucose:float|None=None
    total_cholesterol:float|None=None; triglycerides:float|None=None
    ldl:float|None=None; hdl:float|None=None; uric_acid:float|None=None
    liver:str=""; kidney:str=""; flags:dict=field(default_factory=dict)  # 指标名->"正常/偏高/偏低/建议关注"

@dataclass
class DoctorNote:
    raw:str=""; diagnoses:list[str]=field(default_factory=list); recheck:list[str]=field(default_factory=list)
    medication_notes:list[str]=field(default_factory=list); avoid:list[str]=field(default_factory=list)
    lifestyle_advice:list[str]=field(default_factory=list)

@dataclass
class VideoAnalysis:
    action_type:str=""; findings:list[str]=field(default_factory=list)
    stability:str=""; suggestions:list[str]=field(default_factory=list); simulated:bool=True

@dataclass
class SystemInputs:       # pipeline 唯一入参
    profile:UserProfile; statement_raw:str=""
    wearable:WearableData|None=None; exam:ExamData|None=None
    doctor:DoctorNote|None=None; video:VideoAnalysis|None=None

@dataclass
class AgentSection:       # 每个专项 Agent 的统一输出
    agent_name:str; title:str; content_md:str; risk_notes:list[str]=field(default_factory=list)

@dataclass
class FinalReport:        # 十段结构见 REQUIREMENTS.md 第七节
    created_at:str; profile:UserProfile; overview:str
    data_summary:str; indicator_table_md:str
    sections:list[AgentSection]; weekly_plan_md:str
    safety_changes:list[str]; disclaimer:str
    stats:dict  # {"agents_run":int,"llm_calls":int,"elapsed_sec":float,"mock_mode":bool}
```

## 4. 流水线与回调

`pipeline.run_pipeline(inputs, ui_callback=None, *, cache=None)`：
1. data_parser（自述→UserStatement，体检文本→ExamData，医生文本→DoctorNote）
2. coordinator.build_profile → 健康画像（文字）
3. coordinator.dispatch → 按 REQUIREMENTS.md 五.6 规则决定调用哪些专项 Agent（返回名单及理由，记入日志）
4. 各专项 Agent 顺序执行或复用有效草稿，产出 AgentSection。
5. coordinator.compose_report → FinalReport 草稿。
6. safety_agent.review 审核草稿，storage.save_record 保存结果。规则审核不构成对输出正确性的保证。

`ui_callback(agent_name:str, status:str, message:str)` 包含 start、done、info、reuse 和 failed。综合报告执行记录见 `outputs/run_log.md` 和 `FinalReport.stats["refresh"]`。

### 4.1 资料更新后的局部重算

会话通过 `update_inputs` 替换资料。数据有变化时，移除活跃报告并记录当前消息边界，避免把旧版摘要和对话作为新证据。对话入口的综合分析传入会话内存中的 `DraftCache`。每个专项的 `context()` 同时产生实际入参和比较依据。只在输入、执行类和运行模式均一致时复用审核前草稿。更新后重新生成总览、重新分发并审核所有小节。草稿不写入磁盘，重新打开历史会话后第一次分析全量计算。详见[实验协议](research/PROTOCOL.md)。

## 4.5 v2.1 增补契约：对话式交互 + 选择性调度 + 专家智能体

> 在原有 8 个角色的基础上，专项分析可以先调用知识专家。综合报告与定向分析共享输入结构，各自按不同路径运行。

### 新增文件
```
├── chat_app.py               # 对话式主界面（Streamlit chat 组件）
├── core/
│   ├── router.py             # 意图路由
│   └── session.py            # 会话状态（多轮累积数据 + 对话历史）
├── agents/
│   └── knowledge_expert_agent.py   # 专家智能体（知识服务层）
```

### core/router.py
```python
@dataclass
class RouteDecision:
    mode: str            # "full"（全面报告）| "single"（定向专项）| "chat"（轻量追问）
    agents: list[str]    # single 模式下的专项名单（diet/exercise/sleep/lifestyle/preconsult）
    reason: str          # 决策理由（进思考链展示）

def route(query: str, session: ChatSession) -> RouteDecision
```
- mock：关键词规则（饮食/吃→diet；运动/锻炼→exercise；…；"全面/报告/整体"→full；短句且已有报告→chat）
- LLM：deepseek-chat json_mode。快捷按钮发送的预设指令带前缀 `[task:diet]` 等，路由直接解析前缀跳过判断。

### core/session.py
```python
@dataclass
class ChatSession:
    session_id: str; created_at: str
    messages: list[dict]        # {role: user|assistant|card|thinking, content, meta}
    inputs: SystemInputs        # 多轮累积：表单/上传逐步填充，None 字段表示未提供
    last_report: FinalReport | None
def new_session()->ChatSession; def save_session(s); def load_sessions()->list[dict]  # 持久化 outputs/sessions.json
```

### pipeline 增量
```python
def run_task(session: ChatSession, query: str, decision: RouteDecision, ui_callback=None) -> TaskResult
@dataclass
class TaskResult:
    mode: str; content_md: str            # 对话气泡正文（single=该专项小节；chat=轻量回答）
    report: FinalReport | None            # full 模式复用 run_pipeline 的产物
    thinking: list[dict]                  # [{agent, status, message}] 思考链记录
```
- full 使用会话级草稿；single 调用专项与知识专家，审核小节但不写综合草稿；chat 只检索当前版本的报告与对话。若已有报告因修改资料而失效，追问会先触发综合分析。执行记录中的 think 为路由说明和专家咨询事件。

### agents/knowledge_expert_agent.py（专家智能体）
```python
@dataclass
class ExpertNote:
    topic: str; content_md: str; source: str   # source: "内置知识库(mock)" | "MSD手册RAG"
class KnowledgeExpertAgent(BaseAgent):
    def consult(self, topic: str, question: str) -> ExpertNote
```
- **定位**：知识服务层，不进调度名单，由其他 Agent 调用（体现"专家↔普通智能体"互动）
- mock：内置知识库 dict（≥8 条目：高血脂饮食原则/临界高血压管理/睡眠卫生/心率与运动强度/久坐危害/BMI与减脂/尿酸与饮食/预问诊要点），按 topic+关键词检索拼装
- LLM：当前交互路径使用 deepseek-chat；调用失败时可降级到内置知识库。
- **集成方式**：仅在定向分析中，先 consult 对应领域，再将专家意见以 `expert_note` 关键字参数传入对应专项。全面报告不走此分支。
- **预留 RAG**：`data/msd_index/` 为待接入的检索接口，当前仓库不含外部手册、索引或可用的手册检索实现。

### chat_app.py 交互规格
- 对话流：st.chat_message 气泡；用户/系统/数据卡片/思考链四种消息
- "+"数据菜单：st.popover 内 5 类（基础数据表单/体检PDF/手环CSV/视频/医生文本），提交后数据并入 session.inputs 并在对话流插入卡片摘要
- 快捷选择：5 个专项和全面报告，由选择结果生成 RouteDecision；路由器也支持 `[task:xxx]` 前缀。
- 思考链：st.status 可展开卡片，实时渲染 ui_callback 事件（含 think 状态的决策理由与专家咨询记录），完成后收起
- 侧边栏：历史会话列表（load_sessions，点击恢复）+ 新建会话 + 项目介绍（欢迎页首条 assistant 消息）

## 5. 硬性规则

- 所有 LLM JSON 输出用 json_mode + 容错解析（```json 块提取兜底）
- 任何工具/解析失败不得崩溃：logging.warning + 降级（如体检 PDF 解析失败→提示手动输入）
- 安全边界（REQUIREMENTS.md 第九节）在两处强制执行：各 Agent 的 system prompt + safety_agent 后置审核；免责声明由 report_generator 无条件追加
- mock 模式必须能用 data/ 示例数据端到端跑完全流程并生成完整报告
- API key 不得出现在代码或 git 历史中
