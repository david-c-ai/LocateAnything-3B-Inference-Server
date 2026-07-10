# LocateAnything-3B Inference Server

**[English](./README_EN.md)** | 中文

基于 NVIDIA **LocateAnything-3B** 视觉语言模型的 FastAPI 推理服务。支持目标检测、视觉定位（Grounding）、场景文字检测、GUI 元素定位等多种视觉任务，并提供 **OpenAI 兼容接口**，可直接对接 Midscene 等工具。

---

## 模型介绍

### LocateAnything-3B

| 属性 | 说明 |
|------|------|
| 模型名称 | `LocateAnything-3B` |
| 模型来源 | NVIDIA |
| 模型类型 | 视觉语言模型 (Vision-Language Model) |
| 参数量 | ~3B |
| 支持任务 | 目标检测、短语定位、文本定位、GUI 元素定位、指向定位 |
| 注意力实现 | SDPA (Scaled Dot-Product Attention) |
| 数据类型 | `torch.bfloat16` |
| 生成模式 | `fast` / `slow` / `hybrid`（默认 `hybrid`） |

LocateAnything-3B 是一个多模态视觉语言模型，能够理解图像内容并根据自然语言描述定位图中的目标对象。模型输出特殊标签（如 `<box>`）来表示目标的空间位置，支持归一化坐标（0–1000）。

### 模型下载

| 平台 | 地址 |
|------|------|
| ModelScope（国内推荐） | https://modelscope.cn/models/nvidia/LocateAnything-3B |
| HuggingFace | https://huggingface.co/nvidia/LocateAnything-3B |

---

## 快速开始

### 环境变量

| 变量名 | 默认值 | 说明 |
|--------|--------|------|
| `LA_MODEL_PATH` | `D:\hf_home\LocateAnything-3B` | HuggingFace 模型本地路径 |
| `LA_HOST` | `0.0.0.0` | 服务监听地址 |
| `LA_PORT` | `8000` | 服务端口 |
| `LA_DEVICE` | `cuda` | 推理设备 (`cuda` / `cpu`) |
| `LA_MAX_NEW_TOKENS` | `8192` | 默认最大生成 token 数 |
| `LA_GENERATION_MODE` | `hybrid` | 默认生成模式 (`fast` / `slow` / `hybrid`) |

### 启动服务

```bash
# 安装依赖
pip install fastapi uvicorn torch transformers pillow httpx pydantic

# 设置模型路径（可选，已有默认值）
export LA_MODEL_PATH=/path/to/LocateAnything-3B

# 启动
python server.py
```

服务启动后访问 `http://localhost:8000/` 查看可用端点列表，访问 `http://localhost:8000/health` 进行健康检查。

---

## API 接口

### 图片输入方式

所有需要图片的端点均支持以下两种输入方式（二选一）：

| 方式 | 参数名 | 说明 |
|------|--------|------|
| 文件上传 | `file` | `multipart/form-data` 上传图片文件 |
| Base64 编码 | `image_base64` | 表单字段，传入 Base64 编码字符串（可含 `data:image/...;base64,` 前缀） |

---

### 原生接口

#### `GET /` — 服务信息

返回模型名称、运行状态、设备信息及端点列表。

#### `GET /health` — 健康检查

返回服务健康状态、GPU 信息、VRAM 使用量等。

**响应示例：**

```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda",
  "gpu_name": "NVIDIA GeForce RTX 4090",
  "vram_allocated_gb": 6.82,
  "vram_reserved_gb": 7.15,
  "generation_mode": "hybrid"
}
```

---

#### `POST /predict` — 通用推理

上传图片 + 自由文本查询，获取模型原始回答及解析出的 box / point。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` / `image_base64` | File / string | ✅ | 图片输入 |
| `question` | string | ✅ | 查询文本 |
| `generation_mode` | string | ❌ | 生成模式 |
| `max_new_tokens` | int | ❌ | 最大生成 token 数 |
| `temperature` | float | ❌ | 采样温度（默认 0.7） |

**响应字段：**

| 字段 | 说明 |
|------|------|
| `answer` | 模型原始回答文本 |
| `elapsed_seconds` | 推理耗时（秒） |
| `image_size` | 图片尺寸 `{width, height}` |
| `boxes` | 解析出的边界框列表 `[{x1, y1, x2, y2}, ...]`（像素坐标） |
| `points` | 解析出的点坐标列表 `[{x, y}, ...]`（像素坐标） |

---

#### `POST /detect` — 目标检测

上传图片 + 类别列表，检测图中所有匹配目标的位置。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` / `image_base64` | File / string | ✅ | 图片输入 |
| `categories` | string | ✅ | 逗号分隔的类别列表，如 `"cat,dog,person"` |
| `generation_mode` | string | ❌ | 生成模式 |
| `max_new_tokens` | int | ❌ | 最大生成 token 数 |
| `temperature` | float | ❌ | 采样温度 |

---

#### `POST /ground` — 短语定位

根据自然语言描述，在图中定位匹配的目标。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` / `image_base64` | File / string | ✅ | 图片输入 |
| `phrase` | string | ✅ | 定位描述，如 `"the red car"` |
| `mode` | string | ❌ | `single`（单个目标）或 `multi`（多个目标，默认） |
| `output_type` | string | ❌ | `box`（边界框，默认）或 `point`（点坐标） |
| `generation_mode` | string | ❌ | 生成模式 |
| `max_new_tokens` | int | ❌ | 最大生成 token 数 |
| `temperature` | float | ❌ | 采样温度 |

---

#### `POST /ground-text` — 文本定位

在图片中定位指定的文字内容。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` / `image_base64` | File / string | ✅ | 图片输入 |
| `phrase` | string | ✅ | 要定位的文本描述 |
| `generation_mode` | string | ❌ | 生成模式 |
| `max_new_tokens` | int | ❌ | 最大生成 token 数 |
| `temperature` | float | ❌ | 采样温度 |

---

#### `POST /detect-text` — 场景文字检测

检测图片中的所有文字，以边界框形式返回。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` / `image_base64` | File / string | ✅ | 图片输入 |
| `generation_mode` | string | ❌ | 生成模式 |
| `max_new_tokens` | int | ❌ | 最大生成 token 数 |
| `temperature` | float | ❌ | 采样温度 |

---

#### `POST /point` — 指向定位

返回目标所在位置的点坐标（而非边界框）。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` / `image_base64` | File / string | ✅ | 图片输入 |
| `phrase` | string | ✅ | 目标描述 |
| `generation_mode` | string | ❌ | 生成模式 |
| `max_new_tokens` | int | ❌ | 最大生成 token 数 |
| `temperature` | float | ❌ | 采样温度 |

---

#### `POST /ground-gui` — GUI 元素定位

专门用于 GUI 截图中的元素定位（如按钮、输入框、菜单项等）。

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `file` / `image_base64` | File / string | ✅ | 图片输入 |
| `phrase` | string | ✅ | GUI 元素描述，如 `"submit button"` |
| `output_type` | string | ❌ | `box`（边界框，默认）或 `point`（点坐标） |
| `generation_mode` | string | ❌ | 生成模式 |
| `max_new_tokens` | int | ❌ | 最大生成 token 数 |
| `temperature` | float | ❌ | 采样温度 |

---

### OpenAI 兼容接口

兼容 OpenAI Chat Completions API 格式，方便对接各类上层工具。

#### `GET /v1/models` — 模型列表

```json
{
  "object": "list",
  "data": [
    {
      "id": "LocateAnything-3B",
      "object": "model",
      "created": 1716000000,
      "owned_by": "nvidia"
    }
  ]
}
```

#### `POST /v1/chat/completions` — Chat Completions

**请求体 (`application/json`)：**

```json
{
  "model": "LocateAnything-3B",
  "messages": [
    {
      "role": "user",
      "content": [
        {
          "type": "image_url",
          "image_url": { "url": "https://example.com/image.png" }
        },
        {
          "type": "text",
          "text": "Locate the search button"
        }
      ]
    }
  ],
  "temperature": 0.7,
  "max_tokens": 8192,
  "stream": false
}
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `model` | string | ❌ | 模型名称（默认 `LocateAnything-3B`） |
| `messages` | array | ✅ | 消息列表，需包含至少一张图片 |
| `temperature` | float | ❌ | 采样温度（默认 0.7） |
| `max_tokens` | int | ❌ | 最大生成 token 数 |
| `stream` | bool | ❌ | 是否流式返回（默认 `false`） |
| `top_p` | float | ❌ | Top-p 采样（默认 0.9） |

**图片 URL 支持格式：**

| 格式 | 示例 |
|------|------|
| HTTP/HTTPS | `https://example.com/image.png` |
| Data URI | `data:image/png;base64,iVBOR...` |
| 本地文件 | `file:///path/to/image.png` |

**流式响应**采用 SSE (Server-Sent Events) 格式，与 OpenAI 规范一致。

#### Midscene 自动适配

当检测到请求的系统提示词包含 Midscene locate 特征（`"Identify elements in screenshots"` + `"bounding box"` / `"point"`）时，服务会自动：

1. 从用户消息中提取 `Find: xxx` 格式的定位目标描述
2. 使用 LocateAnything 原生 GUI 定位 prompt 进行推理
3. 返回 Midscene 期望的 JSON 格式：`{"bbox": [x1, y1, x2, y2], "errors": []}`（坐标为 0–1000 归一化值）

---

## 调用示例

### curl — 目标检测

```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@test.jpg" \
  -F "categories=person,car,bicycle"
```

### curl — 短语定位

```bash
curl -X POST http://localhost:8000/ground \
  -F "file=@test.jpg" \
  -F "phrase=the red traffic light" \
  -F "mode=single"
```

### curl — GUI 元素定位

```bash
curl -X POST http://localhost:8000/ground-gui \
  -F "file=@screenshot.png" \
  -F "phrase=Submit button" \
  -F "output_type=box"
```

### Python — OpenAI 兼容调用

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

response = client.chat.completions.create(
    model="LocateAnything-3B",
    messages=[
        {
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "data:image/png;base64,iVBOR..."},
                },
                {"type": "text", "text": "Locate the login button"},
            ],
        }
    ],
)

print(response.choices[0].message.content)
```

---

## 输出格式说明

模型回答中可能包含以下特殊标签：

| 标签 | 格式 | 说明 |
|------|------|------|
| `<box>` (四坐标) | `<box><x1><y1><x2><y2></box>` | 边界框，坐标为 0–1000 归一化值 |
| `<box>` (两坐标) | `<box><x><y></box>` | 点坐标，坐标为 0–1000 归一化值 |

服务端会自动将归一化坐标转换为像素坐标，并在响应的 `boxes` / `points` 字段中返回。

---

## 系统要求

- Python 3.10+
- CUDA 支持的 GPU（推荐 VRAM ≥ 8GB）
- PyTorch 2.0+
- 依赖包：`fastapi`、`uvicorn`、`transformers`、`torch`、`pillow`、`httpx`、`pydantic`
