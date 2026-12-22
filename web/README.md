# 智卷有方难度推理 HTTP 服务

Python 服务实现《10.国赛技术优化方案》第 3.2 节接口，使用本仓库训练得到的模型判断纯文本题目难度。默认加载 E3，不提供判重接口，不改变智卷有方的业务审核或降级流程。

## 安装与启动

在仓库根目录执行，建议 Python 3.11 或更高版本；HTTP 服务的类型声明也兼容 Python 3.9。使用 Python 3.9 时，让 pip 按解释器版本选择兼容的依赖发行版，不要直接复制其他 Python 版本的 site-packages。按目标设备先安装 PyTorch，再安装服务依赖；模型加载不需要下载基座权重，但须保留完整的 `best/` 目录（包括 tokenizer）。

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

每个服务进程只加载一个模型实例，同一时间执行一次推理；一次请求内使用张量批处理。推理在线程中执行，健康检查不会被前向计算阻塞。并发推理返回 429 和 `Retry-After: 1`，没有推理等待队列。使用上述入口启动单进程；不要额外设置多 worker 或自动重载，以免重复占用模型内存。生产环境用 systemd 等进程管理器负责启动和重启，工作目录设置为仓库根目录。

## 接口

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

# 加载真实模型，启动随机回环端口，测试结束自动关闭服务。
python -m web.tests.smoke --device cpu
# 可用 --checkpoint 指定其他模型，--output 指定 JSON 报告路径。
```

2026-12-10，本机 macOS arm64、Python 3.12、CPU 下，20 项服务测试和 4 项原有预处理测试通过。真实 E3 TCP HTTP 测试核对单题及批量结果与原有 `src.predict.predict` 一致（置信度误差小于 0.0001），验证鉴权、无效请求及部分题目跳过。完整环境和三次测量原值见 [CPU 验证记录](validation-cpu.json)。

| 输入 | 1 题 | 8 题 | 32 题 |
| --- | --- | --- | --- |
| 短题目 | 25.86～30.72 ms | 64.95～77.72 ms | 219.26～251.50 ms |
| 截断至 256 token 的长题目 | 57.53～81.28 ms | 406.76～453.41 ms | 1529.53～1801.25 ms |

本次启动含预热约 4.39 秒，未计入请求耗时。每组仅顺序测量三次，不能当作并发压测或 P95，也不代表线上服务器速度。建议联调从每批 1～8 题、单路请求和 5 秒超时开始；在目标设备上用真实题目复测后再调整。32 题是服务默认上限，不是调用方推荐批大小。本次未修改 Java 业务代码，也未连接正在运行的智卷有方后端执行端到端验收。
