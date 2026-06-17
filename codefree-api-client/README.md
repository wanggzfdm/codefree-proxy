# CodeFree API Client (Go)

基于 codefree-cli 调用逻辑实现的 Go 语言 API 客户端，**完全兼容 OpenAI 协议**。

## 功能特性

- **OpenAI 兼容模式**: 作为代理服务器运行，兼容 OpenAI SDK
- **OAuth2 认证**: 读取缓存凭证自动认证
- **流式响应 (SSE)**: 支持 streaming 和非 streaming 模式
- **交互式聊天**: 内置 CLI 聊天模式
- **多轮对话**: 支持上下文对话历史

## 使用模式

### 1. OpenAI 兼容代理模式 (推荐)

启动代理服务器，兼容 OpenAI API 协议：

```bash
./codefree-api-client -mode server -port 8015
```

启动后提供以下端点：
- `POST /v1/chat/completions` - 聊天完成 API
- `GET /v1/models` - 模型列表
- `GET /health` - 健康检查

#### Python 使用示例

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8015",
    api_key="not-needed"  # 不需要真实的 API key
)

# 非流式调用
response = client.chat.completions.create(
    model="codefree/GLM-4.7",
    messages=[
        {"role": "system", "content": "你是一个助手"},
        {"role": "user", "content": "你好，请介绍一下自己"}
    ]
)
print(response.choices[0].message.content)

# 流式调用
stream = client.chat.completions.create(
    model="codefree/GLM-4.7",
    messages=[{"role": "user", "content": "Hello"}],
    stream=True
)
for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

#### JavaScript/TypeScript 使用示例

```typescript
import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "http://localhost:8015",
  apiKey: "not-needed",
});

const response = await client.chat.completions.create({
  model: "codefree/GLM-4.7",
  messages: [{ role: "user", content: "Hello" }],
});

console.log(response.choices[0].message.content);
```

#### cURL 使用示例

```bash
# 非流式
curl http://localhost:8015/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "codefree/GLM-4.7",
    "messages": [{"role": "user", "content": "Hello"}]
  }'

# 流式
curl http://localhost:8015/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{
    "model": "codefree/GLM-4.7",
    "messages": [{"role": "user", "content": "Hello"}],
    "stream": true
  }'
```

### 2. CLI 交互模式

直接命令行交互：

```bash
# 交互式
./codefree-api-client -mode cli

# 单 Prompt
./codefree-api-client -mode cli -prompt "你好，请介绍一下自己"
```

## 配置要求

程序需要以下文件：

1. **凭证文件** (必需):
   - 默认路径：`~/.local/share/codefree-cli/credentials`
   - 格式：JSON，包含 `id_token` 和 `apikey` 字段
   - 可通过 `CODEFREE_CRED_PATH` 环境变量自定义路径

2. **配置文件** (可选):
   - 默认路径：`~/.codefree-o/.local/share/codefree.json`
   - 格式：JSON，包含 `baseUrl` 字段
   - 如未找到，使用默认值 `https://www.srdcloud.cn`
   - 可通过 `CODEFREE_CONFIG_PATH` 环境变量自定义路径

## 凭证文件格式

```json
{
  "id_token": "your_id_token_here",
  "apikey": "your_apikey_here"
}
```

## 可用模型

- `codefree/GLM-4.7` (默认)
- `codefree/Qwen3.5-122B-A10B`

## 构建

```bash
go build -o codefree-api-client .
```

## 依赖

无外部依赖，仅使用 Go 标准库。

## API 兼容性

本代理完全兼容 OpenAI Chat Completions API：

| 端点 | 状态 | 说明 |
|------|------|------|
| `POST /v1/chat/completions` | ✅ | 支持 streaming 和 non-streaming |
| `GET /v1/models` | ✅ | 返回可用模型列表 |
| `GET /health` | ✅ | 健康检查 |

请求参数兼容：
- `model`: 模型名称
- `messages`: 消息数组
- `stream`: 是否流式响应
- `temperature`: 温度参数（保留，后端可能忽略）
- `top_p`: top_p 参数（保留，后端可能忽略）
- `max_tokens`: 最大 token 数（保留，后端可能忽略）
