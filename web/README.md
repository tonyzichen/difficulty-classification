# 智卷有方难度推理服务

Python 服务实现《10.国赛技术优化方案》第 3.2 节接口，使用本仓库训练得到的模型判断纯文本题目难度。默认加载 E3，不提供判重接口，不改变智卷有方的业务审核或降级流程。

## 安装与启动

在仓库根目录执行。MCP 使用官方 Python SDK `mcp==2.4.0`，要求 Python 3.11 或更高版本。Python 3.9 和 3.10 仍可用相同入口启动 REST 和健康检查。按目标设备先安装 PyTorch，再安装服务依赖。推理须提供完整的 `best/` 目录（E3 包含 tokenizer），可通过 `DIFFICULTY_CHECKPOINT` 指定路径。[Python MCP SDK 2.4.0](https://pypi.org/project/mcp/2.4.0/)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch
python -m pip install -r web/requirements.txt

# 替换为自己的 ASCII 鉴权密钥，两端使用相同凭据。
python -m web.serve --token 'your-api-token' --port 8002
```

命令行 `--token` 和 `--port` 优先于对应环境变量；未指定参数时，仍读取 `DIFFICULTY_TOKEN` 和 `DIFFICULTY_PORT`。不指定端口时默认监听 `127.0.0.1:8000`，上面的示例监听 8002；下文 curl 和反向代理的端口需与实际启动端口一致。通过 `python -m web.serve --help` 查看参数。`uvicorn web.app:app` 不是本项目的启动入口。

也可继续通过环境变量启动：

```bash
export DIFFICULTY_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
export DIFFICULTY_DEVICE=cpu
python -m web.serve
```

仅在本地验证时可直接调用 HTTP，正式部署在 HTTPS 反向代理后。服务启动会加载模型、校验三级标签、计算版本并预热；失败时退出，不提供虚假就绪状态。首次启动需等待几秒；启动就绪后日志显示 `model_ready`。

| 环境变量 | 默认值 | 含义 |
| --- | --- | --- |
| `DIFFICULTY_TOKEN` | 无，必填 | 非空 ASCII Bearer 凭据，不允许空白或控制字符 |
| `DIFFICULTY_CHECKPOINT` | 仓库中的 `results/E3/best` | 可替换为其他完整 best 目录；显式相对路径相对启动目录 |
| `DIFFICULTY_DEVICE` | `auto` | `auto` 按 CUDA、MPS、CPU 选择；可显式指定其中一个设备 |
| `DIFFICULTY_HOST` | `127.0.0.1` | 监听地址 |
| `DIFFICULTY_PORT` | `8000` | 监听端口 |
| `DIFFICULTY_MAX_QUESTIONS` | `32` | 单请求题目数量上限 |
| `DIFFICULTY_MAX_BODY_BYTES` | `1048576` | 请求体实际字节数上限，超限返回 413 |

REST 和 MCP 共用一个模型实例和一把进程内推理锁。一次请求内使用张量批处理，推理在线程中执行，健康检查仍可响应。锁已被占用时，REST 返回 HTTP 429 和 `Retry-After: 1`，MCP 工具返回 `MODEL_BUSY`。使用上述入口启动单进程，生产环境可用 systemd 管理进程，工作目录设置为仓库根目录。

## REST 接口

`POST /v1/question-difficulty`，请求头：

```http
Authorization: Bearer <DIFFICULTY_TOKEN>
Content-Type: application/json
```

```bash
curl --fail-with-body http://127.0.0.1:8000/v1/question-difficulty \
  -H "Authorization: Bearer $DIFFICULTY_TOKEN" \
  -H 'Content-Type: application/json' \
  -d '{"requestId":"demo-1","questions":[{"ref":"q-1","stem":"下列哪个数是质数？","questionType":"SINGLE_CHOICE","options":[{"key":"A","text":"4"},{"key":"B","text":"7"},{"key":"C","text":"9"}]}]}'
```

响应结构如下（难度与置信度仅示意，以真实模型结果为准）：

```json
{
  "requestId": "demo-1",
  "modelVersion": "difficulty-<sha256>",
  "results": [
    {"ref": "q-1", "difficulty": "EASY", "confidence": 0.83}
  ]
}
```

- `requestId`、`ref` 为 1～128 字符的非空白字符串，原样回传；同一批次 `ref` 不得重复。`requestId` 用于关联，不实现幂等结果缓存。
- `stem` 是必填非空字符串；`questionType` 必须为下表编码之一。字段类型严格校验，未知字段拒绝接收。
- `options` 可省略或为 null，支持 `{"A":"4","B":"7"}`、`["A. 4","B. 7"]`、`[{"key":"A","text":"4"}]`；对象选项也接受 `content` 作为文本字段，省略 key 时按位置生成 A/B/C。
- `answer` 可传任意 JSON 值，但不会进入模型。训练和预测均仅使用题型、题干与选项。
- 三级标签为 `EASY`、`MEDIUM`、`HARD`；`confidence` 为预测类别的 softmax 概率，不代表经过校准的正确率。
- 复用原有清洗和 256 token 编码截断。依赖图片、缺少材料、选项冲突或不完整等无法预处理的题目会被跳过。部分可处理时 HTTP 200，仅返回有效题目的结果，调用方按 `ref` 对应，缺项沿用原难度；全部跳过返回 422。
- `modelVersion` 是权重、模型配置、标签、编码配置和 tokenizer 文件的 SHA-256 内容摘要，与部署路径无关。运行期间不要改写模型目录；切换模型后重启并更新调用方快照配置。

| 智卷有方题型 | 模型预处理题型 |
| --- | --- |
| `SINGLE_CHOICE` | 单选题 |
| `MULTIPLE_CHOICE` | 多选题 |
| `TRUE_FALSE` | 判断题 |
| `FILL_BLANK` | 填空题 |
| `SHORT_ANSWER` | 简答题 |
| `CALCULATION` | 计算题 |
| `ESSAY`、`CODE` | 解答题 |

`ESSAY`、`CODE` 使用训练预处理已有的通用解答题名称，此映射不表示模型已针对论述题或编程题完成专项效果验证。

错误响应为 `{"code":"...","message":"..."}`，不回显题目、答案或原始错误：

| HTTP | code | 调用方处理 |
| --- | --- | --- |
| 401 | `UNAUTHORIZED` | 检查 Bearer 凭据 |
| 413 | `BODY_TOO_LARGE` | 缩小请求体 |
| 422 | `INVALID_REQUEST`、`TOO_MANY_QUESTIONS`、`NO_VALID_QUESTIONS` | 检查字段、分批或按原难度降级 |
| 429 | `MODEL_BUSY` | 有界退避重试或降级，避免无限重试 |
| 503 | `MODEL_UNAVAILABLE` | 记录异常并沿用原难度 |

服务不会代替智卷有方填入原有难度，该逻辑仍由调用方执行。推理错误不会返回伪造的成功结果。

`GET /health/live` 返回 `{"status":"live"}`；`GET /health/ready` 在模型就绪时返回 `status: ready` 和 `modelVersion`，否则 HTTP 503。健康检查不需要 Token。交互式契约文档位于 `/docs`，可通过 Authorize 填入 Bearer Token 测试；外网代理仅开放所需路径。

## MCP 接口

调用地址为 `http://127.0.0.1:8000/mcp`，正式部署使用 `https://difficulty.example.com/mcp`。服务使用 Streamable HTTP，可协商协议 `2025-11-25`。每个请求都要发送 `Authorization: Bearer <DIFFICULTY_TOKEN>`，限额使用相同的 `DIFFICULTY_MAX_BODY_BYTES`。该地址面向后端调用，带 `Origin` 的请求返回 403。服务采用无状态 JSON 响应，初始化响应不分配 `Mcp-Session-Id`，独立的 GET 事件流返回 405。[Streamable HTTP 规范](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)

智卷有方使用 Java MCP SDK `io.modelcontextprotocol.sdk:mcp:0.18.3` 时，通过 `HttpClientStreamableHttpTransport` 配置地址和请求头。SDK 会发送初始化消息和后续协议头。[Java MCP SDK 0.18.3](https://github.com/modelcontextprotocol/java-sdk/releases/tag/v0.18.3)

```java
var transport = HttpClientStreamableHttpTransport.builder("https://difficulty.example.com")
    .endpoint("/mcp")
    .requestBuilder(HttpRequest.newBuilder().header("Authorization", "Bearer " + token))
    .build();
try (var client = McpClient.sync(transport).build()) {
    var protocolVersion = client.initialize().protocolVersion();
    var tools = client.listTools().tools();
    var result = client.callTool(new McpSchema.CallToolRequest("classify_question_difficulty", Map.of(
        "requestId", "demo-1", "questions", List.of(Map.of(
            "ref", "q-1", "stem", "计算 1 + 1。", "questionType", "CALCULATION")))));
    // 判断 result.isError() 后读取 result.structuredContent() 或错误文本。
}
```

也可用下列 JSON-RPC 请求检查服务。示例使用合成题目，凭据从环境变量读取。

```bash
mcp_post() {
  curl --silent --show-error --fail-with-body http://127.0.0.1:8000/mcp \
    -H "Authorization: Bearer $DIFFICULTY_TOKEN" \
    -H 'Content-Type: application/json' \
    -H 'Accept: application/json, text/event-stream' "$@"
}

mcp_post -d '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-11-25","capabilities":{},"clientInfo":{"name":"difficulty-demo","version":"1"}}}'
# 使用 initialize 返回的 result.protocolVersion 作为后续请求头。
mcp_post -H 'MCP-Protocol-Version: 2025-11-25' \
  -d '{"jsonrpc":"2.0","method":"notifications/initialized"}'
mcp_post -H 'MCP-Protocol-Version: 2025-11-25' \
  -d '{"jsonrpc":"2.0","id":2,"method":"tools/list"}'
mcp_post -H 'MCP-Protocol-Version: 2025-11-25' \
  -d '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"classify_question_difficulty","arguments":{"requestId":"demo-1","questions":[{"ref":"q-1","stem":"计算 1 + 1。","questionType":"CALCULATION"}]}}}'
```

`tools/call` 的 `arguments` 直接使用 REST 请求对象，`questions` 可含一题或多题。成功响应的 `result.structuredContent` 与 REST 响应字段一致，`result.content[0].text` 也提供相同的 JSON。预测值和版本在下面仅作示意。

```json
{
  "jsonrpc": "2.0",
  "id": 3,
  "result": {
    "isError": false,
    "structuredContent": {
      "requestId": "demo-1",
      "modelVersion": "difficulty-<sha256>",
      "results": [{"ref": "q-1", "difficulty": "EASY", "confidence": 0.83}]
    },
    "content": [{"type": "text", "text": "{\"requestId\":\"demo-1\",\"modelVersion\":\"difficulty-<sha256>\",\"results\":[{\"ref\":\"q-1\",\"difficulty\":\"EASY\",\"confidence\":0.83}]}"}]
  }
}
```

部分题目被跳过时仍返回成功，按 `ref` 关联结果。工具执行错误通过 HTTP 200 返回 `result.isError: true`，解析 `result.content[0].text` 中的 JSON，例如 `{"code":"MODEL_BUSY","message":"模型繁忙，请稍后重试"}`。稳定错误码有 `INVALID_REQUEST`、`TOO_MANY_QUESTIONS`、`NO_VALID_QUESTIONS`、`MODEL_BUSY` 和 `MODEL_UNAVAILABLE`。鉴权失败、请求体超限分别返回 HTTP 401、413，JSON-RPC 消息错误通过 `error` 返回。

## HTTPS 及智卷有方配置

下面是 Nginx 已具备证书时的 server 配置片段，需替换域名和证书路径。代理与 Python 服务部署于同一主机，Python 保持回环监听：

```nginx
server {
    listen 443 ssl;
    server_name difficulty.example.com;
    ssl_certificate /etc/nginx/certs/fullchain.pem;
    ssl_certificate_key /etc/nginx/certs/privkey.pem;

    location = /v1/question-difficulty {
        client_max_body_size 1m;
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Authorization $http_authorization;
        proxy_set_header Host $host;
        proxy_connect_timeout 3s;
        proxy_read_timeout 10s;
        access_log off;
    }
    location = /mcp {
        client_max_body_size 1m;
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Authorization $http_authorization;
        proxy_set_header Host $host;
        proxy_connect_timeout 3s;
        proxy_read_timeout 10s;
        access_log off;
    }
    location / { return 404; }
}
```

代理的请求体限制需与 `DIFFICULTY_MAX_BODY_BYTES` 一致；代理先拒绝的 413 可能是 HTML，调用方应以 HTTP 状态降级。日志配置不要包含 Authorization、请求体或答案。Python 入口关闭访问日志，仅输出版本、请求 ID、题数、耗时、完成状态及跳过原因类别；不输出异常原文。健康检查从宿主机回环地址访问。

在智卷有方后端进程设置：

```bash
SPECIALTY_DIFFICULTY_ENABLED=true
SPECIALTY_DIFFICULTY_URL=https://difficulty.example.com/v1/question-difficulty
SPECIALTY_DIFFICULTY_TOKEN=<与DIFFICULTY_TOKEN相同的凭据>
SPECIALTY_DIFFICULTY_MODEL=<health/ready返回的modelVersion>
SPECIALTY_DIFFICULTY_REVISION=<health/ready返回的modelVersion>
SPECIALTY_DIFFICULTY_TIMEOUT=5s
SPECIALTY_DIFFICULTY_INCLUDE_ANSWER=false
```

模型版本应使用实际值，不要原样填写占位符。当前调用方读取 `requestId`、`modelVersion`、`results`，无需额外响应包装。关闭开关、超时、HTTP 错误或结果缺项时，继续由它按原业务规则降级。

## 测试与实测记录

```bash
python -m pip install -r web/tests/requirements.txt
python -m unittest discover -s web/tests -v
python -m unittest discover -s tests -v

# 加载 checkpoint，启动随机回环端口并在测试结束后自动关闭服务。
python -m web.tests.smoke --device cpu
# 可用 --checkpoint 指定其他模型，--output 指定 JSON 报告路径。
```

2026-12-24 在 macOS arm64、Python `3.12.16`、Python MCP SDK `2.4.0` 下，33 项 Web 测试（24 项原有测试和 9 项 MCP 测试）及 4 项原有预处理测试通过。用临时 TextCNN checkpoint 在 CPU 上跑通 TCP 冒烟测试，单题、批量和部分结果的 `requestId`、模型版本、题目 `ref`、难度和置信度与 REST 一致。OpenJDK `17.0.21` 上使用 Java MCP SDK `0.18.3` 连接同一启动入口，实测协商 `2025-11-25`，工具发现、成功与失败结果解析、无效凭据拒绝均通过。仓库当前缺少正式 E3 checkpoint，本次实测使用合成题目和临时权重。

2026-12-10，本机 macOS arm64、Python 3.12、CPU 下，20 项服务测试和 4 项原有预处理测试通过。真实 E3 TCP HTTP 测试核对单题及批量结果与原有 `src.predict.predict` 一致（置信度误差小于 0.0001），验证鉴权、无效请求及部分题目跳过。完整环境和三次测量原值见 [CPU 验证记录](validation-cpu.json)。

| 输入 | 1 题 | 8 题 | 32 题 |
| --- | --- | --- | --- |
| 短题目 | 25.86～30.72 ms | 64.95～77.72 ms | 219.26～251.50 ms |
| 截断至 256 token 的长题目 | 57.53～81.28 ms | 406.76～453.41 ms | 1529.53～1801.25 ms |

本次启动含预热约 4.39 秒，未计入请求耗时。每组仅顺序测量三次，不能当作并发压测或 P95，也不代表线上服务器速度。建议联调从每批 1～8 题、单路请求和 5 秒超时开始；在目标设备上用真实题目复测后再调整。32 题是服务默认上限，不是调用方推荐批大小。本次未修改 Java 业务代码，也未连接正在运行的智卷有方后端执行端到端验收。
