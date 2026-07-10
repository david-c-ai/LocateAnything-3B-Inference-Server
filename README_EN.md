# LocateAnything-3B Inference Server

English | **[中文](./README.md)**

A FastAPI inference server for NVIDIA's **LocateAnything-3B** vision-language model. Supports object detection, visual grounding, scene text detection, GUI element localization, and more. Provides an **OpenAI-compatible API** that works seamlessly with tools like Midscene.

---

## Model Overview

### LocateAnything-3B

| Property | Description |
|----------|-------------|
| Model Name | `LocateAnything-3B` |
| Provider | NVIDIA |
| Model Type | Vision-Language Model (VLM) |
| Parameters | ~3B |
| Supported Tasks | Object Detection, Phrase Grounding, Text Grounding, GUI Grounding, Pointing |
| Attention | SDPA (Scaled Dot-Product Attention) |
| Data Type | `torch.bfloat16` |
| Generation Modes | `fast` / `slow` / `hybrid` (default: `hybrid`) |

LocateAnything-3B is a multimodal vision-language model capable of understanding image content and locating target objects based on natural language descriptions. The model outputs special tags (e.g., `<box>`) to represent spatial positions using normalized coordinates (0–1000).

### Model Download

| Platform | URL |
|----------|-----|
| HuggingFace | https://huggingface.co/nvidia/LocateAnything-3B |
| ModelScope (China) | https://modelscope.cn/models/nvidia/LocateAnything-3B |

---

## Quick Start

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LA_MODEL_PATH` | `D:\hf_home\LocateAnything-3B` | Local path to the HuggingFace model |
| `LA_HOST` | `0.0.0.0` | Server bind address |
| `LA_PORT` | `8000` | Server port |
| `LA_DEVICE` | `cuda` | Inference device (`cuda` / `cpu`) |
| `LA_MAX_NEW_TOKENS` | `8192` | Default max tokens to generate |
| `LA_GENERATION_MODE` | `hybrid` | Default generation mode (`fast` / `slow` / `hybrid`) |

### Launch

```bash
# Install dependencies
pip install fastapi uvicorn torch transformers pillow httpx pydantic

# Set model path (optional, has default)
export LA_MODEL_PATH=/path/to/LocateAnything-3B

# Start the server
python server.py
```

Once running, visit `http://localhost:8000/` for the endpoint list, or `http://localhost:8000/health` for a health check.

---

## API Reference

### Image Input

All endpoints that require an image accept it in one of two ways (choose one):

| Method | Parameter | Description |
|--------|-----------|-------------|
| File Upload | `file` | `multipart/form-data` image file upload |
| Base64 | `image_base64` | Form field with a Base64-encoded string (may include `data:image/...;base64,` prefix) |

---

### Native Endpoints

#### `GET /` — Server Info

Returns model name, runtime status, device info, and the list of available endpoints.

#### `GET /health` — Health Check

Returns service health status, GPU info, and VRAM usage.

**Response Example:**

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

#### `POST /predict` — General Inference

Upload an image and provide a free-text query. Returns the model's raw answer along with parsed boxes/points.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` / `image_base64` | File / string | ✅ | Image input |
| `question` | string | ✅ | Query text |
| `generation_mode` | string | ❌ | Generation mode |
| `max_new_tokens` | int | ❌ | Max tokens to generate |
| `temperature` | float | ❌ | Sampling temperature (default: 0.7) |

**Response Fields:**

| Field | Description |
|-------|-------------|
| `answer` | Raw model output text |
| `elapsed_seconds` | Inference time in seconds |
| `image_size` | Image dimensions `{width, height}` |
| `boxes` | Parsed bounding boxes `[{x1, y1, x2, y2}, ...]` (pixel coordinates) |
| `points` | Parsed point coordinates `[{x, y}, ...]` (pixel coordinates) |

---

#### `POST /detect` — Object Detection

Upload an image with a list of category names to detect all matching objects.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` / `image_base64` | File / string | ✅ | Image input |
| `categories` | string | ✅ | Comma-separated category list, e.g., `"cat,dog,person"` |
| `generation_mode` | string | ❌ | Generation mode |
| `max_new_tokens` | int | ❌ | Max tokens to generate |
| `temperature` | float | ❌ | Sampling temperature |

---

#### `POST /ground` — Phrase Grounding

Locate objects in the image matching a natural language description.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` / `image_base64` | File / string | ✅ | Image input |
| `phrase` | string | ✅ | Grounding description, e.g., `"the red car"` |
| `mode` | string | ❌ | `single` (one target) or `multi` (multiple targets, default) |
| `output_type` | string | ❌ | `box` (bounding box, default) or `point` (point coordinate) |
| `generation_mode` | string | ❌ | Generation mode |
| `max_new_tokens` | int | ❌ | Max tokens to generate |
| `temperature` | float | ❌ | Sampling temperature |

---

#### `POST /ground-text` — Text Grounding

Locate specific text content within the image.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` / `image_base64` | File / string | ✅ | Image input |
| `phrase` | string | ✅ | Text description to locate |
| `generation_mode` | string | ❌ | Generation mode |
| `max_new_tokens` | int | ❌ | Max tokens to generate |
| `temperature` | float | ❌ | Sampling temperature |

---

#### `POST /detect-text` — Scene Text Detection

Detect all text in the image and return bounding boxes for each text region.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` / `image_base64` | File / string | ✅ | Image input |
| `generation_mode` | string | ❌ | Generation mode |
| `max_new_tokens` | int | ❌ | Max tokens to generate |
| `temperature` | float | ❌ | Sampling temperature |

---

#### `POST /point` — Pointing

Returns point coordinates (instead of bounding boxes) for the target location.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` / `image_base64` | File / string | ✅ | Image input |
| `phrase` | string | ✅ | Target description |
| `generation_mode` | string | ❌ | Generation mode |
| `max_new_tokens` | int | ❌ | Max tokens to generate |
| `temperature` | float | ❌ | Sampling temperature |

---

#### `POST /ground-gui` — GUI Element Grounding

Specialized for locating UI elements in screenshots (e.g., buttons, input fields, menu items).

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` / `image_base64` | File / string | ✅ | Image input |
| `phrase` | string | ✅ | GUI element description, e.g., `"submit button"` |
| `output_type` | string | ❌ | `box` (bounding box, default) or `point` (point coordinate) |
| `generation_mode` | string | ❌ | Generation mode |
| `max_new_tokens` | int | ❌ | Max tokens to generate |
| `temperature` | float | ❌ | Sampling temperature |

---

### OpenAI-Compatible Endpoints

Compatible with the OpenAI Chat Completions API format, enabling integration with a wide range of third-party tools.

#### `GET /v1/models` — List Models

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

**Request Body (`application/json`):**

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

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `model` | string | ❌ | Model name (default: `LocateAnything-3B`) |
| `messages` | array | ✅ | Message list; must include at least one image |
| `temperature` | float | ❌ | Sampling temperature (default: 0.7) |
| `max_tokens` | int | ❌ | Max tokens to generate |
| `stream` | bool | ❌ | Enable streaming response (default: `false`) |
| `top_p` | float | ❌ | Top-p sampling (default: 0.9) |

**Supported Image URL Formats:**

| Format | Example |
|--------|---------|
| HTTP/HTTPS | `https://example.com/image.png` |
| Data URI | `data:image/png;base64,iVBOR...` |
| Local File | `file:///path/to/image.png` |

**Streaming responses** use the SSE (Server-Sent Events) format, fully compliant with the OpenAI specification.

#### Midscene Auto-Adaptation

When the system prompt contains Midscene locate signatures (`"Identify elements in screenshots"` + `"bounding box"` / `"point"`), the server automatically:

1. Extracts the grounding target from the user message in `Find: xxx` format
2. Uses LocateAnything's native GUI grounding prompt for inference
3. Returns the JSON format expected by Midscene: `{"bbox": [x1, y1, x2, y2], "errors": []}` (coordinates normalized to 0–1000)

---

## Usage Examples

### curl — Object Detection

```bash
curl -X POST http://localhost:8000/detect \
  -F "file=@test.jpg" \
  -F "categories=person,car,bicycle"
```

### curl — Phrase Grounding

```bash
curl -X POST http://localhost:8000/ground \
  -F "file=@test.jpg" \
  -F "phrase=the red traffic light" \
  -F "mode=single"
```

### curl — GUI Element Grounding

```bash
curl -X POST http://localhost:8000/ground-gui \
  -F "file=@screenshot.png" \
  -F "phrase=Submit button" \
  -F "output_type=box"
```

### Python — OpenAI-Compatible Client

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

## Output Format

The model's response may contain the following special tags:

| Tag | Format | Description |
|-----|--------|-------------|
| `<box>` (4 coords) | `<box><x1><y1><x2><y2></box>` | Bounding box with normalized coordinates (0–1000) |
| `<box>` (2 coords) | `<box><x><y></box>` | Point coordinate with normalized values (0–1000) |

The server automatically converts normalized coordinates to pixel coordinates and returns them in the `boxes` / `points` response fields.

---

## Requirements

- Python 3.10+
- CUDA-capable GPU (VRAM ≥ 8GB recommended)
- PyTorch 2.0+
- Dependencies: `fastapi`, `uvicorn`, `transformers`, `torch`, `pillow`, `httpx`, `pydantic`

---

## License

This project uses the LocateAnything-3B model from NVIDIA. Please refer to the [model's license](https://huggingface.co/nvidia/LocateAnything-3B) for terms of use.
