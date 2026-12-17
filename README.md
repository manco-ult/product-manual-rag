# Product Manual RAG · 产品手册图文问答

上传 PDF 或 Markdown 手册，用自然语言查询设备的接口、指示灯和操作步骤。系统先确认产品型号，再检索对应手册，逐段返回回答，并在需要时展示手册原图。开启 DeepSeek 联网搜索后，还能从回答中的引用跳转到相关网页。

[图文问答](#图文问答) · [手册导入](#手册导入) · [检索流程](#检索流程) · [本地运行](#本地运行) · [存储部署与备份](deploy/README.md) · [接口示例](#接口示例) · [源码导航](#源码导航)

## 图文问答

> 华为显示器 B3-211H 的电源指示灯白色闪烁代表什么？请附上手册里的指示灯示意图。

这次查询找到了三种指示灯状态。白色常亮表示开机，熄灭表示关机，白色闪烁表示睡眠。回答下方附有手册中的设备示意图，点击可查看原图。

![图文问答实拍，回答解释 B3-211H 的指示灯状态，并展示手册中的设备示意图](docs/images/manual-qa.jpg)

如果用户只说“华为擎云电脑”，而库里同时有 B530 和 B730，系统可以先请用户选择型号。用户在同一会话中回复“B730”后，系统结合上一个问题继续检索。

## 手册导入

将文件拖入导入页后，可展开运行日志查看当前步骤和各节点耗时。下图是另一次独立演示，使用华为擎云 B730 的 13 页 PDF。页面显示 8 步全部完成，耗时约 1 分 29 秒，实际写入 37 个手册片段。该耗时来自一次本地运行，受设备、模型加载和网络影响。

![手册导入实拍，展示 B730 手册的完成状态、文档切分、名称识别、向量化与入库耗时](docs/images/manual-import.jpg)

## 检索流程

```mermaid
flowchart TD
    A[用户问题与会话历史] --> B{能否确认型号}
    B -->|需要补充| C[返回澄清问题]
    B -->|已确认| D[限定型号并改写问题]
    D --> E[问题文本混合检索]
    D --> F[HyDE 生成假设文档并混合检索]
    E --> G[RRF 融合排序]
    F --> G
    G --> H[BGE Reranker 重排与截断]
    D -. 可选 .-> W[DeepSeek 网页搜索与型号过滤]
    W --> H
    H --> I[依据入选手册和网页生成回答]
    I --> J[SSE 输出正文、网页来源与手册插图]
    I --> K[MongoDB 保存会话]
```

- **让图片可以被文字检索**。MinerU 将 PDF 转为 Markdown。视觉模型结合插图和上下文生成中文描述，导入服务保留图片引用，把原件与插图存入 MinIO。前端通过问答服务读取插图。
- **先匹配型号，再检索内容**。Milvus 分别保存产品名称和手册片段。确认型号后，两路查询都使用 BGE-M3 生成稠密与稀疏向量，兼顾语义和具体的型号、术语。
- **区分检索线索与回答依据**。HyDE 生成的假设文档只用于召回。RRF 按片段 ID 合并两路排名，重排模型再按问题与片段的相关性筛选，回答模型读取入选的手册片段和网页摘要。

## 本地运行

以下命令适用于 Linux 或 WSL，使用 Python 3.11。导入页和问答页由各自的 FastAPI 服务提供，无需另行构建前端。

### 1. 准备环境

```bash
git clone https://github.com/manco-ult/product-manual-rag.git
cd product-manual-rag
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision
python -m pip install -r knowledge/requirements.txt
```

使用 GPU 时，请按设备和 CUDA 环境选择 PyTorch 安装包。若需导入 PDF，建议用 uv 单独安装 MinerU，避免解析和检索依赖互相影响。

```bash
uv tool install "mineru[core]==2.5.4" --python 3.11
mineru --help
```

如果找不到命令，在配置中指定 `MINERU_EXECUTABLE`。首次解析需要准备 MinerU 模型，已配置本地权重时可设 `MINERU_MODEL_SOURCE=local`。若 PDF 缺少内嵌中文字体，可将 `MINERU_FONT_DIR` 指向本机字体目录。

### 2. 配置存储和模型

**首次部署**　使用 Docker Compose v2 启动依赖。初始化脚本生成随机密码，并将存储连接参数写入两份本地配置。已有文件会保留，请按[部署指南](deploy/README.md)核对已有配置。

```bash
python deploy/init_env.py
docker compose --env-file deploy/.env -f deploy/compose.yaml up -d --wait
```

[Compose 模板](deploy/compose.yaml) 启动五个容器。Milvus 的元数据、内部对象与本地数据分别使用独立命名卷。手册文件另存于应用 MinIO，会话写入 MongoDB。容器重建后可继续挂载原卷。[备份与恢复](deploy/README.md#停机备份)覆盖六个卷。

**已有存储服务**　跳过以上两条命令，按[配置示例](knowledge/.env.example)创建或编辑 `knowledge/.env`。导入与问答必须使用同一组集合和存储桶。

| 组件 | 示例地址或目录 | 用途 |
| --- | --- | --- |
| Milvus | `127.0.0.1:19530` | 产品索引 `kb_item_names_v1` 与片段索引 `kb_chunks_v1` |
| MinIO | `127.0.0.1:9000` | 填写 `MINIO_ACCESS_KEY`、`MINIO_SECRET_KEY` 和桶名 |
| MongoDB | `127.0.0.1:27017` | 保存会话，默认数据库为 `kb001` |
| BAAI/bge-m3 | `models/bge-m3` | 生成稠密、稀疏向量 |
| BAAI/bge-reranker-large | `models/bge-reranker-large` | 对候选片段重排 |

下载两套 BGE 权重，放到表中目录或修改 `BGE_M3_PATH` 和 `BGE_RERANKER_LARGE`。路径相对仓库根目录解析，支持 `~`。默认使用 CPU，使用 GPU 时可设 `BGE_DEVICE=cuda:0`，按硬件能力启用 `BGE_FP16=1`。

配置兼容 OpenAI 接口的 `OPENAI_API_BASE`、`DEEPSEEK_API_KEY` 或 `OPENAI_API_KEY`，以及 `LLM_DEFAULT_MODEL`、`ITEM_MODEL`、`VL_MODEL`。图文导入要求视觉模型支持图片输入。若设置 `MODEL_ENV_FILE`，模型地址、密钥与模型名统一从该文件读取。

#### 可选的 DeepSeek 联网搜索

使用 DeepSeek 官方模型端点时，可在 `knowledge/.env` 中打开[网页搜索 API](https://api-docs.deepseek.com/zh-cn/guides/search/)，重启问答服务生效。示例默认关闭，直接调用 Search 会单独计费。

```dotenv
DEEPSEEK_SEARCH_ENABLED=true
DEEPSEEK_SEARCH_COUNT=3
DEEPSEEK_SEARCH_TIMEOUT=5
```

- 型号确认后，每轮将改写后的问题发给 DeepSeek 一次，可能包含历史对话中提取的条件。涉及敏感信息时请关闭此功能。需要澄清型号时跳过检索。
- 搜索与本地两路检索并行。标题和摘要按可识别的型号代码过滤，候选与本地 RRF 结果一起重排。网页编号对应重排后的文档位置。回答引用的网页链接由服务端补齐，插图仍来自本地手册。
- 搜索超时、限流或响应无效时继续使用本地手册。若两个搜索开关同时开启，只调用 DeepSeek。要关闭网页检索，请将 `DEEPSEEK_SEARCH_ENABLED` 和 `DASHSCOPE_MCP_ENABLED` 都设为 `false`。
- 例如导入 B3-211H 手册后，可问“华为显示器 B3-211H 的屏幕尺寸和刷新率是多少？请结合网上公开的产品参数回答，标明网页来源。”展开问答进度查看搜索步骤。搜索结果及引用数量会随网页内容与重排结果变化。

### 3. 启动两个服务

在仓库根目录打开两个终端，分别运行以下命令。任务状态和流式队列保存在进程内，每个服务使用一个 worker。

**终端一 · 导入服务**

```bash
source .venv/bin/activate
python -m uvicorn knowledge.api.import_router:create_app --factory --host 127.0.0.1 --port 8000
```

**终端二 · 问答服务**

```bash
source .venv/bin/activate
python -m uvicorn knowledge.api.query_router:create_app --factory --host 127.0.0.1 --port 8001
```

打开 [手册导入页](http://127.0.0.1:8000/import.html)，上传一份有权使用的手册。任务完成后，打开 [图文问答页](http://127.0.0.1:8001/chat.html)，在问题里写明手册中的产品型号。要验证图片展示，可询问设备外观或接口位置，并要求附上示意图。

> 仓库只包含代码和界面截图。示例手册、模型权重、数据库内容和密钥均需自行准备。图文内容可能发送至所配置的模型服务，请勿上传敏感资料。

## 接口示例

将下方型号替换为已导入的产品。首次请求可以传入 `session_id: null`，后续追问复用返回的 `session_id`。

```bash
curl -sS http://127.0.0.1:8001/query \
  -H 'Content-Type: application/json' \
  -d '{"query":"华为显示器 B3-211H 的电源指示灯白色闪烁代表什么？","session_id":null,"is_stream":false}'
```

流式模式先将 `is_stream` 设为 `true`，再用返回的 `task_id` 订阅事件。收到 `final` 后，客户端应关闭连接。

```bash
curl -N "http://127.0.0.1:8001/stream/<task_id>"
```

| 服务 | 方法与路径 | 返回内容 |
| --- | --- | --- |
| 导入 | `POST /upload` | 表单字段 `file`，返回导入任务 ID |
| 导入 | `GET /status/{task_id}` | 已完成步骤、进行中步骤及耗时 |
| 问答 | `POST /query` | 普通模式返回完整回答，流式模式返回任务 ID |
| 问答 | `GET /stream/{task_id}` | `progress` 阶段进度、`delta` 增量正文、`final` 最终回答 |
| 问答 | `GET /history/{session_id}` | 会话历史，默认最多 50 条 |

## 源码导航

| 从哪里读起 | 主要内容 |
| --- | --- |
| [导入工作流](knowledge/processor/import_process/main_graph.py) · [图片处理](knowledge/processor/import_process/nodes/md_img.py) | PDF 与 Markdown 分支、插图描述、文档切分和索引构建 |
| [问答工作流](knowledge/processor/query_process/main_graph.py) · [产品确认](knowledge/processor/query_process/nodes/item_name_confirm.py) | 多轮问题改写、型号澄清和检索分支 |
| [网页搜索](knowledge/processor/query_process/nodes/deepseek_search.py) · [双路融合](knowledge/processor/query_process/nodes/rrf.py) · [重排](knowledge/processor/query_process/nodes/rerank.py) | 合并候选片段、相关性评分和动态截断 |
| [问答路由](knowledge/api/query_router.py) · [事件队列](knowledge/utils/sse_util.py) · [聊天页](knowledge/front/chat.html) | 提交任务、推送流式事件、加载手册插图 |

运行离线测试可检查配置路径、页面同源请求、PDF 命令参数、提示词变量以及搜索过滤与异常降级。

```bash
python -m unittest discover -s tests -v
```

**当前限制**　默认关闭联网检索。多产品比较可能遗漏部分型号的证据，流式断线后暂不支持续传，清空会话的服务端接口仍待完善。
