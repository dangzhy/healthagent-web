"""专家智能体 / 知识服务层（agents/knowledge_expert_agent.py）。

契约（ARCHITECTURE.md 4.5）：

```python
@dataclass
class ExpertNote:
    topic: str; content_md: str; source: str   # "内置知识库(mock)" | "MSD手册RAG"
class KnowledgeExpertAgent(BaseAgent):
    def consult(self, topic: str, question: str) -> ExpertNote
```

定位：知识服务层，**不进调度名单**，由其它 Agent 在生成建议前调用，体现"专家↔
普通智能体"互动。检索优先级：`data/msd_index/`（MSD 手册 RAG，若存在）→ LLM
（deepseek-reasoner 临床知识顾问）→ 内置知识库（mock，断网兜底，≥8 条目）。
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agents.base import BaseAgent
from core.llm import MockModeActive, chat

# 专项 Agent 引用专家结论时统一标注（供 weave_expert_note 使用）。
EXPERT_CITATION = "（参考专家智能体·内置知识库）"

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # healthagent-web/
_MSD_INDEX_DIR = os.path.join(_HERE, "data", "msd_index")


@dataclass
class ExpertNote:
    topic: str
    content_md: str
    source: str  # "内置知识库(mock)" | "MSD手册RAG" | "DeepSeek临床知识顾问"


# --- 内置知识库（mock 兜底）：≥8 条，每条 150-300 字，专业但通俗 -----------------
#   每条附 keywords，consult 用 topic+question 命中打分检索。
_KNOWLEDGE_BASE: list[dict] = [
    {
        "topic": "高血脂饮食原则",
        "keywords": ["血脂", "甘油三酯", "胆固醇", "低密度", "ldl", "血脂偏高", "饮食", "diet", "高脂"],
        "content_md": (
            "血脂偏高（如甘油三酯、低密度脂蛋白胆固醇升高）的饮食管理，核心是控制总能量与"
            "“坏脂肪”来源。建议：①减少油炸、肥肉、动物油、奶油糕点和反式脂肪，用蒸煮炖拌"
            "替代煎炸；②每天保证一拳蔬菜、适量全谷物和豆制品，可溶性膳食纤维（燕麦、豆类）"
            "有助于降低胆固醇吸收；③用鱼类、去皮禽肉、坚果（每天一小把）提供优质脂肪，每周"
            "两次深海鱼；④把含糖饮料、奶茶、精制甜点降到偶尔，过量糖分会升高甘油三酯；⑤限酒。"
            "以上为生活方式建议，指标持续异常或需用药请遵医嘱，由医生或营养师评估。"
        ),
    },
    {
        "topic": "临界高血压管理",
        "keywords": ["血压", "临界", "高血压", "130", "140", "收缩压", "舒张压"],
        "content_md": (
            "血压处于临界偏高（约 130-139/85-89 mmHg）时，多数人可先通过生活方式干预观察。"
            "要点：①限盐，每日食盐控制在 5 克以内，警惕咸菜、酱料、加工肉和外卖的隐形钠；"
            "②规律有氧运动（快走、慢跑、游泳），每周累计 150 分钟，但高强度前建议先确认心血管"
            "安全；③控制体重，BMI 每下降一点，血压通常随之改善；④减少饮酒、戒烟、保证睡眠、"
            "缓解压力；⑤定期在安静休息后测量并记录血压趋势。若多次测量持续升高、或伴随头痛、"
            "胸闷、视物模糊，应及时就医评估，是否用药由医生决定，不可自行购药调整。"
        ),
    },
    {
        "topic": "睡眠卫生",
        "keywords": ["睡眠", "失眠", "熬夜", "作息", "睡不着", "困", "深睡", "入睡"],
        "content_md": (
            "改善睡眠的基础是稳定的睡眠卫生习惯。建议：①固定起床时间（比固定入睡更重要），"
            "即使前一晚睡差也按时起，帮助校准生物钟；②睡前 1 小时进入“降速区”，减少强光和"
            "高刺激屏幕内容，可做拉伸、温水洗漱、纸质阅读；③睡前 4-6 小时避免咖啡因（咖啡、"
            "浓茶、奶茶）和大量进食，睡前避免饮酒助眠（会打断深睡）；④床只用于睡觉，20 分钟"
            "睡不着就起身做安静活动，有困意再回床；⑤白天适度光照和运动、午睡不超过 30 分钟。"
            "若长期入睡困难、早醒、白天功能明显受损，或伴打鼾憋醒，建议就医排查。"
        ),
    },
    {
        "topic": "心率与运动强度",
        "keywords": ["心率", "运动强度", "运动", "锻炼", "靶心率", "有氧", "强度", "跑步"],
        "content_md": (
            "用心率把控运动强度，简单实用。最大心率可粗估为 220 减年龄；中等强度约为最大心率"
            "的 60%-70%，主观感受是“能说完整句子但唱不了歌”；高强度为 70%-85%。初学者应从"
            "中等强度、循序渐进开始，先建立每周规律（如快走 20-30 分钟、每周 3-5 次），再逐步"
            "增加时长与强度。静息心率长期上升、运动中出现胸痛、明显气短、头晕或心悸，应立即"
            "停止并就医确认安全。运动前充分热身、运动后拉伸，避免憋气和突然冲刺。有血压偏高、"
            "心血管病史或不适症状者，制定运动计划前建议先咨询医生。"
        ),
    },
    {
        "topic": "久坐危害与对策",
        "keywords": ["久坐", "屏幕", "起身", "工位", "学习", "办公", "静态"],
        "content_md": (
            "长时间久坐与代谢下降、血液循环变差、颈肩腰背劳损及情绪问题相关，且这种风险不能"
            "完全靠一次集中运动抵消。对策强调“打断久坐”：①每 30-60 分钟起身活动 2-3 分钟，"
            "接水、走动、拉伸或原地踏步；②用站立办公、步行会议、走楼梯等把活动嵌入日常；"
            "③屏幕前保持屏幕上缘与视线齐平、双脚踏地、腰背有支撑，定时远眺放松眼睛；④每天"
            "累积步数目标可从 6000 起步逐步提升。把“减少连续久坐时间”当作和“增加运动量”同等"
            "重要的目标，对代谢和精神状态都有帮助。"
        ),
    },
    {
        "topic": "BMI与减脂",
        "keywords": ["bmi", "减脂", "体重", "肥胖", "超重", "减肥", "体脂"],
        "content_md": (
            "BMI（体重÷身高的平方）是体重管理的粗筛指标，我国成人 24 及以上为超重、28 及以上"
            "为肥胖，但它不反映体脂分布，需结合腰围看。健康减脂的关键是可持续的能量缺口："
            "①饮食上优先保证蛋白质和蔬菜、减少高糖高油和含糖饮料，而非极端节食；②有氧结合"
            "抗阻训练，抗阻有助于保留肌肉、维持代谢；③减重速度以每周 0.5-1 公斤为宜，过快"
            "易反弹并影响健康；④关注睡眠和压力，睡眠不足会增加食欲、削弱自控。把目标拆成"
            "小步、记录进度，比追求短期“速瘦”更有效。指标异常者建议在医生或营养师指导下进行。"
        ),
    },
    {
        "topic": "尿酸与饮食",
        "keywords": ["尿酸", "嘌呤", "痛风", "高尿酸", "海鲜", "内脏"],
        "content_md": (
            "尿酸偏高时，饮食上应控制嘌呤和果糖摄入，帮助减少尿酸生成、促进排泄。建议："
            "①限制动物内脏、浓肉汤、部分海鲜（如沙丁鱼、贝类）和大量红肉等高嘌呤食物；"
            "②严格限酒，尤其啤酒和烈酒，酒精会升高尿酸并抑制排泄；③少喝含果糖饮料和奶茶，"
            "果糖会促进尿酸生成；④每天充足饮水（无禁忌时约 1.5-2 升）帮助排泄；⑤多吃蔬菜、"
            "适量低脂奶制品，咖啡和樱桃对部分人有帮助。多数蔬菜嘌呤影响不大，不必因此不吃菜。"
            "若已出现关节红肿热痛或反复发作，应就医，是否用药由医生评估，不可自行长期服药。"
        ),
    },
    {
        "topic": "预问诊要点",
        "keywords": ["预问诊", "就医", "症状", "问诊", "看病", "沟通", "红旗"],
        "content_md": (
            "就医前整理信息能显著提高问诊效率。建议按以下清单准备：①主诉——最困扰的症状是"
            "什么、从何时开始、持续多久、是加重还是缓解；②诱因与规律——和熬夜、运动、进食、"
            "情绪、体位是否相关，发作时间和频率；③伴随表现——是否有胸痛、呼吸困难、心悸、"
            "头晕、晕厥、剧烈头痛、出冷汗等；④背景——既往病史、家族史、当前用药（带药盒或"
            "处方）、近期新增或停用药物；⑤已有数据——体检报告、手环记录的心率/血氧/血压趋势。"
            "出现持续或剧烈的胸痛、呼吸困难、晕厥、剧烈头痛等红旗信号，应立即就医而非等待预约。"
        ),
    },
]


def weave_expert_note(content_md: str, expert_note: str) -> str:
    """把专家结论融入专项 Agent 的输出，并附统一来源标注。

    专项 Agent 在 mock/LLM 输出末尾调用；``expert_note`` 为空时原样返回，
    保证默认行为不变。
    """
    if not expert_note:
        return content_md
    return (
        content_md.rstrip()
        + "\n\n## 专家智能体补充\n"
        + expert_note.rstrip()
        + f"\n\n{EXPERT_CITATION}"
    )


class KnowledgeExpertAgent(BaseAgent):
    name = "专家智能体"
    emoji = "📚"

    def consult(self, topic: str, question: str) -> ExpertNote:
        """就某领域问题给出知识结论。RAG → LLM → 内置库 三级降级，永不抛错。"""
        # 1) MSD 手册 RAG（预留：索引存在才走检索，逻辑后续接入）
        rag = self._consult_rag(topic, question)
        if rag is not None:
            return rag
        # 2) LLM（deepseek-reasoner 临床知识顾问）；mock 模式抛错→内置库
        try:
            return self._consult_llm(topic, question)
        except MockModeActive:
            return self._consult_mock(topic, question)
        except Exception:  # noqa: BLE001 - 任何 LLM 异常都降级内置库，不得中断
            import logging

            logging.warning("专家智能体 LLM 咨询失败，降级内置知识库", exc_info=True)
            return self._consult_mock(topic, question)

    # BaseAgent 抽象占位（本 Agent 以 consult 为入口）。
    def _run(self, topic: str, question: str) -> ExpertNote:
        return self._consult_llm(topic, question)

    def mock_run(self, topic: str, question: str) -> ExpertNote:
        return self._consult_mock(topic, question)

    # ------------------------------------------------------------ RAG（预留）
    def _consult_rag(self, topic: str, question: str) -> ExpertNote | None:
        """MSD 手册 RAG 分支（预留）。

        TODO(T-later): 接入 MSD-Manual-Portable。当 ``data/msd_index/`` 存在时，
        用向量检索取回最相关片段，拼装为 ExpertNote(source="MSD手册RAG")。
        当前仅保留函数壳与降级判断——索引目录不存在则返回 None，走内置库/LLM。
        """
        if not os.path.isdir(_MSD_INDEX_DIR):
            return None
        # TODO: 实际检索逻辑（加载索引 → 相似度召回 → 片段重排 → 拼装 ExpertNote）。
        return None

    # ------------------------------------------------------------ LLM
    def _consult_llm(self, topic: str, question: str) -> ExpertNote:
        messages = [
            {
                "role": "system",
                "content": (
                    "你是临床知识顾问，面向健康管理场景提供权威、通俗、可操作的知识解释。"
                    "只做知识科普与生活方式指导，不诊断疾病、不开处方、不建议自行调整药物；"
                    "涉及异常指标或红旗症状时提醒就医。输出中文 Markdown，200-300 字。"
                ),
            },
            {"role": "user", "content": f"主题：{topic}\n具体问题：{question}"},
        ]
        # 交互路径改用 deepseek-chat：reasoner 单次 30-60s，多专项时累计数分钟，
        # 曾导致前端长时间无输出（白屏）且超时异常被静默降级到内置库，
        # 让用户误以为"没接入 API"。知识科普场景 chat 档质量足够。
        content_md = chat(messages, model="deepseek-chat").strip()
        return ExpertNote(topic=topic, content_md=content_md, source="DeepSeek临床知识顾问")

    # ------------------------------------------------------------ mock
    def _consult_mock(self, topic: str, question: str) -> ExpertNote:
        haystack = f"{topic} {question}".lower()
        scored: list[tuple[int, dict]] = []
        for entry in _KNOWLEDGE_BASE:
            score = sum(1 for kw in entry["keywords"] if kw.lower() in haystack)
            if score:
                scored.append((score, entry))
        scored.sort(key=lambda x: x[0], reverse=True)

        if scored:
            picked = [e for _, e in scored[:2]]  # 取最相关的 1-2 条拼装
            body = "\n\n".join(f"**{e['topic']}**\n{e['content_md']}" for e in picked)
            resolved_topic = picked[0]["topic"]
        else:
            # 无命中：给通用健康管理提示，仍返回可用结论。
            resolved_topic = topic or "健康管理通则"
            body = (
                "暂无该主题的针对性词条，给出通用原则：均衡饮食、规律作息、循序渐进运动、"
                "减少久坐与含糖饮料、保证睡眠与情绪管理；任何指标持续异常或出现红旗症状"
                "（持续胸痛、呼吸困难、晕厥、剧烈头痛等）应及时就医，用药遵医嘱。"
            )
        return ExpertNote(topic=resolved_topic, content_md=body, source="内置知识库(mock)")


if __name__ == "__main__":
    expert = KnowledgeExpertAgent()
    for t, q in [
        ("运动强度", "临界高血压的运动注意事项"),
        ("饮食营养", "血脂偏高、BMI偏高、爱喝奶茶怎么吃"),
        ("尿酸", "尿酸偏高饮食注意"),
        ("未知主题", "随便问问"),
    ]:
        note = expert.consult(t, q)
        print(f"[{note.source}] {note.topic}: {note.content_md[:40]}...")
