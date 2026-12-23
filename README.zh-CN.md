# finops-dispute-agent

> **项目状态：开发进行中 / 架构已冻结（Work in Progress / Architecture Frozen）**  
> 当前仓库已完成 `PR-0` 工程底座、CI 门禁与核心架构决策记录（ADR）冻结，后续运行时模块按既定架构边界分阶段合入。

[English](README.md) | [简体中文](README.zh-CN.md)

面向金融运营内部争议处理场景的企业级 AI Agent 系统，基于 **LangGraph 1.3.5**、**PostgreSQL 16 + pgvector**、**MCP v2.4（Streamable HTTP）** 与 **Chatwoot v4.21.0-ce** 构建。系统聚焦确定性人机协同审批（HITL）、零信任工具网关隔离、入模前金融 PII 脱敏与全链路可审计闭环。

---

## 系统全景架构

```mermaid
flowchart LR
    CW["Chatwoot v4.21.0-ce\n(Webhook 与内部备注)"] -->|HMAC Webhook <200ms| API["FastAPI 入口\n与审批 REST 接口"]
    API -->|同事务落库| PG_AUDIT[("PG16: audit Schema\nagent_jobs / pii_vault\ntool_artifacts / idempotency")]
    CW_REDIS[("Chatwoot 专属 Redis 7.4\n(物理隔离，绝不共用)")] --- CW

    PG_AUDIT -->|SKIP LOCKED + 会话锁\n+ fencing_epoch| WORKER["Agent Worker\n(非 Root 只读根文件系统)"]
    WORKER -->|入模前同步 PII 脱敏| LG["LangGraph 1.3.5 主图\n(AsyncPostgresSaver 3.3.0)"]
    LG <-->|状态检查点| PG_LG[("PG16: langgraph Schema")]
    LG -->|只读检索子图\nrecursion_limit=6| MCP_R["MCP 网关\n/internal/mcp/read"]
    LG -->|审批门禁 -> interrupt\n防 TOCTOU 二次复核| MCP_W["MCP 网关\n/internal/mcp/write"]

    MCP_R -->|Pre-filter ACL + RRF\nhnsw.iterative_scan| PG_RAG[("PG16: rag Schema\npolicy_chunks")]
    MCP_R -->|CoreBankingAdapter| PG_CORE[("PG16: mock_core Schema")]
    MCP_W -->|CoreBankingAdapter\n+ 幂等账本| PG_CORE
    MCP_W -->|低权限 Service Token\n+ source_id 对账| CW

    LG -->|OpenAI 兼容协议\n隐式前缀缓存| LLM["主力: DeepSeek-V4.1-Flash\n兜底: Qwen4-Max"]
    MCP_R -->|纯云端 API| EMB["云端 Embedding / Rerank"]
    LG -->|OTel + mask_otel_spans| LF["Langfuse v5.3\n(Cloud 或按需自托管)"]
```

---

## 四 Schema 数据边界（单 PG16 实例隔离）

系统采用单一 `pgvector/pgvector:0.8.7-pg16` 实例承载两个权限隔离的独立数据库：`chatwoot_production`（`chatwoot_app`）与 `finops_agent`（`agent_app`，物理禁止连接 Chatwoot 数据库）。Agent **绝不共用 Chatwoot Redis**，所有任务队列、同会话串行锁、幂等账本及加密 PII 均在 `finops_agent` 库内以数据库事务收口：

| Schema | 核心表与数据职责 | 访问路径与工程约束 |
| :--- | :--- | :--- |
| `langgraph` | LangGraph 检查点与线程状态 | 仅由 `AsyncPostgresSaver 3.3.0` 读写；状态中仅存句柄指针与脱敏令牌，严禁明文 PII |
| `rag` | `policy_chunks`（向量、`jieba` 预分词、`pg_trgm`、`clearance_level`） | 仅经 `/internal/mcp/read` 只读访问；强制 Pre-filter ACL 与 `SET LOCAL hnsw.iterative_scan = relaxed_order;` |
| `audit` | `agent_jobs`、`audit_events`、`pii_vault`（Fernet 密文）、`tool_artifacts`、`mcp_idempotency_ledger` | 同步事务落库；叠加部分唯一索引或事务级咨询锁与 `fencing_epoch` 防止并发竞态与过期写回 |
| `mock_core` | 模拟核心账务、账户状态与风控记录 | 仅允许 MCP 网关经由 `CoreBankingAdapter` 抽象读写，严禁 LangGraph 节点直连数据表 |

详见 [ADR-0001](docs/adr/0001-single-pg16-four-schema-isolation.md)。

---

## L1–L3 确定性审批矩阵

高风险资金与客诉操作完全由纯 Python 确定性规则裁决，严格对齐国家金融监督管理总局《关于银行业保险业人工智能安全开发应用的指导意见》（**金发〔2026〕8号**）已核实监管主题域、TC260-PG-20266A、OWASP Agentic Security（`ASI01`–`ASI10`）及 GB 45438-2025 AI 内容标识要求：

| 风险等级 | 确定性触发条件 | 执行路径 | 强制安全与合规防线 |
| :--- | :--- | :--- | :--- |
| **L1** | 只读查证、制度条文检索、内部备注草稿，或金额不超过 `HITL_L1_MAX_AMOUNT_CENTS` 且频次正常的常规处置 | 自动执行并全程留痕 | 入模前 6 类金融 PII 校验位脱敏、强制引用 `chunk_id`（`FIN-OUT-04`）、GB 45438-2025 显式文本与隐式元数据标识 |
| **L2** | 调账金额位于 `(L1_MAX, L2_MAX]`、涉及制度例外，或命中单次策略预警 | 在零副作用 `hitl_approval_gate` 触发 `interrupt()` 挂起，等待单人人工审批 | 挂起前落库 `proposal_hash`、划账前实时防 TOCTOU 二次复核、24 小时超时 Fail-Closed 自动取消、剥离推理旁白的轻量语义核验（5–8s 超时闭锁） |
| **L3** | 赔付超过 `HITL_L2_MAX_AMOUNT_CENTS`、疑似拆单行为、`consecutive_policy_denials >= 3`，或冻结账户覆盖操作 | 挂起并强制进入双人复核（四眼原则）审批流 | 覆盖全部 L2 防线 + 双独立操作员签批、`mcp_idempotency_ledger` + `source_id` 双防重、`FINOPS_AGENT_EMERGENCY_STOP` 急停开关 |

详见 [ADR-0003](docs/adr/0003-deterministic-l1-l3-hitl-and-anti-toctou.md)。

---

## 诚实非目标声明（Non-Goals）

为将运行风险、本机内存占用（≤ 3.65 GB）与合规审计链控制在可验证边界内，本项目**明确不引入**以下设计：

1. **不做流式工具边生成边抢跑**：严禁在模型输出未闭合、安全门禁未通过前抢跑执行工具；只读工具受限并发，写工具严格串行并受幂等账本约束。
2. **不做多智能体自由群聊（Swarm）**：固定采用「1 个主 LangGraph 状态机 + 1 个物理只读检索子图」最小拓扑，确保监管审查下的确定性因果链。
3. **不做跨案件自动记忆提取与后台整理**：金融场景属于多租户强隔离域，自动跨工单记忆会带来客户串台及特批规则漂移风险；知识更新统一走离线人工复盘与版本化入库 `rag.policy_chunks`。
4. **不用概率型 LLM 分类器审批资金，不落盘永久放行特批**：资金写操作 100% 由确定性规则 + 人工终决控制，单次审批永不固化为长期自动放行策略。
5. **不引入 OS 沙箱池、Shell/文件系统工具与本地模型权重**：工具面严格收敛为强类型业务 MCP 工具（零 Shell、零文件读写、零任意 URL），容器运行于非 Root 只读根文件系统，Embedding/Rerank 与 LLM 全部走合规云端 API。
6. **不覆盖基座大模型预训练合规备案**：本项目定位为企业内部应用侧运营辅助 Agent，调用合规商业云 API，不涉及基座模型训练语料治理。

---

## 核心架构决策记录（ADR）

| 编号 | 决策主题 |
| :--- | :--- |
| [0001](docs/adr/0001-single-pg16-four-schema-isolation.md) | 单 PG16 四 Schema 隔离、不共用 Chatwoot Redis 与 `audit.agent_jobs` 会话串行化 |
| [0002](docs/adr/0002-dual-mcp-gateway-and-credential-isolation.md) | 同进程双隔离 MCP 网关（`/read` vs `/write`）、Manifest SHA-256 锁、`X-FinOps-Context` 防 IDOR 与 `CoreBankingAdapter` |
| [0003](docs/adr/0003-deterministic-l1-l3-hitl-and-anti-toctou.md) | 确定性 L1–L3 审批矩阵、零副作用 `interrupt()`、提案签名哈希与防 TOCTOU 二次重查 |
| [0004](docs/adr/0004-context-pointerization-and-cache-boundary.md) | 大输出指针化入 `audit.tool_artifacts`、不可变 `verified_ledger` 与隐式前缀缓存边界 |

---

## 本地研发速览

环境前置：**Python 3.12**、**uv** 与 **Docker**。

```bash
cp .env.example .env
uv sync --all-groups
make lint
make typecheck
make test
```

完整目录契约与校验命令见 [AGENTS.md](AGENTS.md) 与 [Makefile](Makefile)。

## 许可证

本项目基于 [MIT License](LICENSE) 开源。
