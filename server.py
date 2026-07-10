"""
LocateAnything-3B FastAPI 推理服务器
NVIDIA LocateAnything 视觉语言模型 - 支持目标检测、文本定位、GUI定位等任务
"""
import re
import os
import io
import json
import uuid
import base64
import time
import logging
from typing import Optional, List, Union, Literal

import httpx
import torch
import uvicorn
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from transformers import AutoModel, AutoTokenizer, AutoProcessor

# ============================================================
# 配置
# ============================================================
MODEL_PATH = os.environ.get("LA_MODEL_PATH", r"D:\hf_home\LocateAnything-3B")
HOST = os.environ.get("LA_HOST", "0.0.0.0")
PORT = int(os.environ.get("LA_PORT", "8000"))
DEVICE = os.environ.get("LA_DEVICE", "cuda")
DTYPE = torch.bfloat16
MAX_NEW_TOKENS = int(os.environ.get("LA_MAX_NEW_TOKENS", "8192"))
GENERATION_MODE = os.environ.get("LA_GENERATION_MODE", "hybrid")  # fast | slow | hybrid

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("locateanything")

# ============================================================
# 模型加载
# ============================================================
class LocateAnythingWorker:
    """LocateAnything 推理 Worker"""

    def __init__(self, model_path: str, device: str = "cuda", dtype=torch.bfloat16):
        self.device = device
        self.dtype = dtype

        logger.info(f"正在加载模型: {model_path}")
        logger.info(f"设备: {device}, 数据类型: {dtype}")
        start = time.time()

        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

        # 使用 SDPA 注意力 (MagiAttention 在 Windows 上不可用，会自动回退)
        self.model = AutoModel.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            _attn_implementation="sdpa",
        ).to(device).eval()

        elapsed = time.time() - start
        vram_used = torch.cuda.max_memory_allocated() / 1024**3 if device == "cuda" else 0
        logger.info(f"模型加载完成! 耗时: {elapsed:.1f}s, VRAM 使用: {vram_used:.2f} GB")

    @torch.no_grad()
    def predict(
        self,
        image: Image.Image,
        question: str,
        generation_mode: str = None,
        max_new_tokens: int = None,
        temperature: float = 0.7,
        verbose: bool = False,
    ) -> dict:
        generation_mode = generation_mode or GENERATION_MODE
        max_new_tokens = max_new_tokens or MAX_NEW_TOKENS

        messages = [
            {"role": "user", "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ]}
        ]

        text = self.processor.py_apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=images, videos=videos, return_tensors="pt"
        ).to(self.device)

        pixel_values = inputs["pixel_values"].to(self.dtype)
        input_ids = inputs["input_ids"]
        image_grid_hws = inputs.get("image_grid_hws", None)

        start = time.time()
        response = self.model.generate(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=inputs["attention_mask"],
            image_grid_hws=image_grid_hws,
            tokenizer=self.tokenizer,
            max_new_tokens=max_new_tokens,
            use_cache=True,
            generation_mode=generation_mode,
            temperature=temperature,
            do_sample=True,
            top_p=0.9,
            repetition_penalty=1.1,
            verbose=verbose,
        )
        elapsed = time.time() - start

        result = {
            "answer": response[0] if isinstance(response, tuple) else response,
            "elapsed_seconds": round(elapsed, 2),
        }
        if isinstance(response, tuple) and len(response) >= 3:
            result["history"] = response[1]
            result["stats"] = response[2]
        return result

    def detect(self, image: Image.Image, categories: list[str], **kwargs) -> dict:
        cats = "</c>".join(categories)
        prompt = f"Locate all the instances that matches the following description: {cats}."
        return self.predict(image, prompt, **kwargs)

    def ground_single(self, image: Image.Image, phrase: str, **kwargs) -> dict:
        prompt = f"Locate a single instance that matches the following description: {phrase}."
        return self.predict(image, prompt, **kwargs)

    def ground_multi(self, image: Image.Image, phrase: str, **kwargs) -> dict:
        prompt = f"Locate all the instances that match the following description: {phrase}."
        return self.predict(image, prompt, **kwargs)

    def ground_text(self, image: Image.Image, phrase: str, **kwargs) -> dict:
        prompt = f"Please locate the text referred as {phrase}."
        return self.predict(image, prompt, **kwargs)

    def detect_text(self, image: Image.Image, **kwargs) -> dict:
        prompt = "Detect all the text in box format."
        return self.predict(image, prompt, **kwargs)

    def ground_gui(self, image: Image.Image, phrase: str, output_type: str = "box", **kwargs) -> dict:
        if output_type == "point":
            prompt = f"Point to: {phrase}."
        else:
            prompt = f"Locate the region that matches the following description: {phrase}."
        return self.predict(image, prompt, **kwargs)

    def point(self, image: Image.Image, phrase: str, **kwargs) -> dict:
        prompt = f"Point to: {phrase}."
        return self.predict(image, prompt, **kwargs)

    @staticmethod
    def parse_boxes(answer: str, image_width: int, image_height: int) -> list[dict]:
        boxes = []
        for m in re.finditer(r"<box><(\d+)><(\d+)><(\d+)><(\d+)></box>", answer):
            x1, y1, x2, y2 = [int(g) for g in m.groups()]
            boxes.append({
                "x1": round(x1 / 1000 * image_width, 1),
                "y1": round(y1 / 1000 * image_height, 1),
                "x2": round(x2 / 1000 * image_width, 1),
                "y2": round(y2 / 1000 * image_height, 1),
            })
        return boxes

    @staticmethod
    def parse_points(answer: str, image_width: int, image_height: int) -> list[dict]:
        points = []
        for m in re.finditer(r"<box><(\d+)><(\d+)></box>", answer):
            x, y = int(m.group(1)), int(m.group(2))
            points.append({
                "x": round(x / 1000 * image_width, 1),
                "y": round(y / 1000 * image_height, 1),
            })
        return points


# ============================================================
# FastAPI 应用
# ============================================================
app = FastAPI(
    title="LocateAnything-3B Inference Server",
    description="NVIDIA LocateAnything 视觉语言模型推理服务 - 支持目标检测、视觉定位、文本检测等",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

worker: Optional[LocateAnythingWorker] = None


@app.on_event("startup")
async def startup():
    global worker
    worker = LocateAnythingWorker(MODEL_PATH, DEVICE, DTYPE)


# ============================================================
# 请求/响应模型
# ============================================================
class PredictRequest(BaseModel):
    question: str = Field(..., description="查询文本/提示词")
    generation_mode: Optional[str] = Field(None, description="生成模式: fast/slow/hybrid")
    max_new_tokens: Optional[int] = Field(None, description="最大生成token数")
    temperature: Optional[float] = Field(0.7, description="采样温度")


class DetectRequest(BaseModel):
    categories: List[str] = Field(..., description="目标类别列表")
    generation_mode: Optional[str] = None
    max_new_tokens: Optional[int] = None
    temperature: Optional[float] = 0.7


class GroundRequest(BaseModel):
    phrase: str = Field(..., description="定位描述短语")
    output_type: Optional[str] = Field("box", description="输出类型: box/point")
    generation_mode: Optional[str] = None
    max_new_tokens: Optional[int] = None
    temperature: Optional[float] = 0.7


class TextGroundRequest(BaseModel):
    phrase: str = Field(..., description="要定位的文本")
    generation_mode: Optional[str] = None
    max_new_tokens: Optional[int] = None
    temperature: Optional[float] = 0.7


# ============================================================
# 辅助函数
# ============================================================
async def load_image_from_upload(file: UploadFile) -> Image.Image:
    contents = await file.read()
    return Image.open(io.BytesIO(contents)).convert("RGB")


def load_image_from_base64(data: str) -> Image.Image:
    if "," in data:
        data = data.split(",", 1)[1]
    img_bytes = base64.b64decode(data)
    return Image.open(io.BytesIO(img_bytes)).convert("RGB")


# ============================================================
# API 端点
# ============================================================
@app.get("/")
async def root():
    return {
        "model": "LocateAnything-3B",
        "status": "running",
        "device": DEVICE,
        "dtype": str(DTYPE),
        "generation_mode": GENERATION_MODE,
        "endpoints": [
            "POST /v1/chat/completions - OpenAI 兼容接口 (Midscene 可直接调用)",
            "GET  /v1/models - OpenAI 兼容模型列表",
            "POST /predict - 通用推理 (上传图片 + 查询)",
            "POST /detect - 目标检测 (上传图片 + 类别列表)",
            "POST /ground - 短语定位 (上传图片 + 描述)",
            "POST /ground-text - 文本定位 (上传图片 + 文本)",
            "POST /detect-text - 场景文字检测 (上传图片)",
            "POST /point - 指向定位 (上传图片 + 描述)",
            "POST /ground-gui - GUI定位 (上传图片 + 描述)",
            "GET /health - 健康检查",
        ],
    }


@app.get("/health")
async def health():
    if worker is None:
        raise HTTPException(status_code=503, detail="模型尚未加载完成")
    vram_allocated = torch.cuda.memory_allocated() / 1024**3 if DEVICE == "cuda" else 0
    vram_reserved = torch.cuda.memory_reserved() / 1024**3 if DEVICE == "cuda" else 0
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": DEVICE,
        "gpu_name": torch.cuda.get_device_name(0) if DEVICE == "cuda" else "N/A",
        "vram_allocated_gb": round(vram_allocated, 2),
        "vram_reserved_gb": round(vram_reserved, 2),
        "generation_mode": GENERATION_MODE,
    }


@app.post("/predict")
async def predict(
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    question: str = Form(...),
    generation_mode: Optional[str] = Form(None),
    max_new_tokens: Optional[int] = Form(None),
    temperature: Optional[float] = Form(0.7),
):
    """通用推理: 上传图片 + 查询文本"""
    if file:
        image = await load_image_from_upload(file)
    elif image_base64:
        image = load_image_from_base64(image_base64)
    else:
        raise HTTPException(status_code=400, detail="请提供图片 (file 或 image_base64)")

    result = worker.predict(
        image, question,
        generation_mode=generation_mode,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    w, h = image.size
    result["image_size"] = {"width": w, "height": h}
    result["boxes"] = LocateAnythingWorker.parse_boxes(result["answer"], w, h)
    result["points"] = LocateAnythingWorker.parse_points(result["answer"], w, h)
    return result


@app.post("/detect")
async def detect(
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    categories: str = Form(..., description="逗号分隔的类别列表"),
    generation_mode: Optional[str] = Form(None),
    max_new_tokens: Optional[int] = Form(None),
    temperature: Optional[float] = Form(0.7),
):
    """目标检测: 上传图片 + 类别"""
    if file:
        image = await load_image_from_upload(file)
    elif image_base64:
        image = load_image_from_base64(image_base64)
    else:
        raise HTTPException(status_code=400, detail="请提供图片")

    cats = [c.strip() for c in categories.split(",")]
    result = worker.detect(
        image, cats,
        generation_mode=generation_mode,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )

    w, h = image.size
    result["image_size"] = {"width": w, "height": h}
    result["boxes"] = LocateAnythingWorker.parse_boxes(result["answer"], w, h)
    return result


@app.post("/ground")
async def ground(
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    phrase: str = Form(...),
    mode: Optional[str] = Form("multi", description="single 或 multi"),
    output_type: Optional[str] = Form("box", description="box 或 point"),
    generation_mode: Optional[str] = Form(None),
    max_new_tokens: Optional[int] = Form(None),
    temperature: Optional[float] = Form(0.7),
):
    """短语定位: 上传图片 + 描述"""
    if file:
        image = await load_image_from_upload(file)
    elif image_base64:
        image = load_image_from_base64(image_base64)
    else:
        raise HTTPException(status_code=400, detail="请提供图片")

    if output_type == "point":
        result = worker.point(image, phrase, generation_mode=generation_mode,
                              max_new_tokens=max_new_tokens, temperature=temperature)
    elif mode == "single":
        result = worker.ground_single(image, phrase, generation_mode=generation_mode,
                                       max_new_tokens=max_new_tokens, temperature=temperature)
    else:
        result = worker.ground_multi(image, phrase, generation_mode=generation_mode,
                                      max_new_tokens=max_new_tokens, temperature=temperature)

    w, h = image.size
    result["image_size"] = {"width": w, "height": h}
    result["boxes"] = LocateAnythingWorker.parse_boxes(result["answer"], w, h)
    result["points"] = LocateAnythingWorker.parse_points(result["answer"], w, h)
    return result


@app.post("/ground-text")
async def ground_text(
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    phrase: str = Form(...),
    generation_mode: Optional[str] = Form(None),
    max_new_tokens: Optional[int] = Form(None),
    temperature: Optional[float] = Form(0.7),
):
    """文本定位: 在图片中找到指定文本"""
    if file:
        image = await load_image_from_upload(file)
    elif image_base64:
        image = load_image_from_base64(image_base64)
    else:
        raise HTTPException(status_code=400, detail="请提供图片")

    result = worker.ground_text(image, phrase, generation_mode=generation_mode,
                                 max_new_tokens=max_new_tokens, temperature=temperature)

    w, h = image.size
    result["image_size"] = {"width": w, "height": h}
    result["boxes"] = LocateAnythingWorker.parse_boxes(result["answer"], w, h)
    return result


@app.post("/detect-text")
async def detect_text(
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    generation_mode: Optional[str] = Form(None),
    max_new_tokens: Optional[int] = Form(None),
    temperature: Optional[float] = Form(0.7),
):
    """场景文字检测: 检测图片中所有文字"""
    if file:
        image = await load_image_from_upload(file)
    elif image_base64:
        image = load_image_from_base64(image_base64)
    else:
        raise HTTPException(status_code=400, detail="请提供图片")

    result = worker.detect_text(image, generation_mode=generation_mode,
                                 max_new_tokens=max_new_tokens, temperature=temperature)

    w, h = image.size
    result["image_size"] = {"width": w, "height": h}
    result["boxes"] = LocateAnythingWorker.parse_boxes(result["answer"], w, h)
    return result


@app.post("/point")
async def point(
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    phrase: str = Form(...),
    generation_mode: Optional[str] = Form(None),
    max_new_tokens: Optional[int] = Form(None),
    temperature: Optional[float] = Form(0.7),
):
    """指向定位: 指向图片中指定目标的点"""
    if file:
        image = await load_image_from_upload(file)
    elif image_base64:
        image = load_image_from_base64(image_base64)
    else:
        raise HTTPException(status_code=400, detail="请提供图片")

    result = worker.point(image, phrase, generation_mode=generation_mode,
                           max_new_tokens=max_new_tokens, temperature=temperature)

    w, h = image.size
    result["image_size"] = {"width": w, "height": h}
    result["points"] = LocateAnythingWorker.parse_points(result["answer"], w, h)
    return result


@app.post("/ground-gui")
async def ground_gui(
    file: Optional[UploadFile] = File(None),
    image_base64: Optional[str] = Form(None),
    phrase: str = Form(...),
    output_type: Optional[str] = Form("box", description="box 或 point"),
    generation_mode: Optional[str] = Form(None),
    max_new_tokens: Optional[int] = Form(None),
    temperature: Optional[float] = Form(0.7),
):
    """GUI 元素定位"""
    if file:
        image = await load_image_from_upload(file)
    elif image_base64:
        image = load_image_from_base64(image_base64)
    else:
        raise HTTPException(status_code=400, detail="请提供图片")

    result = worker.ground_gui(image, phrase, output_type=output_type,
                                generation_mode=generation_mode,
                                max_new_tokens=max_new_tokens, temperature=temperature)

    w, h = image.size
    result["image_size"] = {"width": w, "height": h}
    result["boxes"] = LocateAnythingWorker.parse_boxes(result["answer"], w, h)
    result["points"] = LocateAnythingWorker.parse_points(result["answer"], w, h)
    return result


# ============================================================
# OpenAI 兼容 API (/v1/chat/completions)
# ============================================================

# --- OpenAI 请求/响应模型 ---

class OpenAIImageURL(BaseModel):
    url: str
    detail: Optional[str] = "auto"


class OpenAIContentPart(BaseModel):
    type: str  # "text" or "image_url"
    text: Optional[str] = None
    image_url: Optional[OpenAIImageURL] = None


class OpenAIMessage(BaseModel):
    role: str = "user"
    content: Union[str, List[OpenAIContentPart]]


class OpenAIChatRequest(BaseModel):
    model: str = "LocateAnything-3B"
    messages: List[OpenAIMessage]
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = None
    stream: Optional[bool] = False
    top_p: Optional[float] = 0.9


class OpenAIUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class OpenAIChoice(BaseModel):
    index: int = 0
    message: dict
    finish_reason: str = "stop"


class OpenAIChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str = "LocateAnything-3B"
    choices: List[OpenAIChoice]
    usage: OpenAIUsage


class OpenAIModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int = 0
    owned_by: str = "nvidia"


# --- 图片加载辅助函数 ---

async def load_image_from_url(url: str) -> Image.Image:
    """从 URL 加载图片 (支持 http/https/data URI)"""
    if url.startswith("data:"):
        # data:image/png;base64,xxxx
        return load_image_from_base64(url)
    elif url.startswith("file://"):
        path = url[7:]
        return Image.open(path).convert("RGB")
    else:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            return Image.open(io.BytesIO(resp.content)).convert("RGB")


# --- Midscene locate 请求检测与转换 ---

def _is_midscene_locate_request(system_text: str) -> bool:
    """
    检测系统提示词是否为 Midscene 的 locate (元素定位) 请求。
    Midscene locate 的系统提示词包含 "Identify elements in screenshots"
    和 "bounding box" / "point" 等关键词。
    """
    if not system_text:
        return False
    # Midscene locate 系统提示词的关键特征
    has_element_identify = "Identify elements in screenshots" in system_text
    has_bbox_or_point = "bounding box" in system_text.lower() or "point" in system_text.lower()
    has_output_format = "Output Format" in system_text or "output format" in system_text
    return has_element_identify and (has_bbox_or_point or has_output_format)


def _extract_find_phrase(user_text: str) -> str:
    """
    从 Midscene 的 user 消息中提取定位目标描述。
    Midscene 的 locate user 消息格式为: "Find: {element_description}"
    可能还附带 <page_structure> 信息。
    """
    # 移除 <page_structure> 部分
    text = re.split(r"<page_structure>", user_text, maxsplit=1)[0].strip()

    # 提取 "Find: xxx" 中的 xxx
    match = re.search(r"Find:\s*(.+)", text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()

    # 如果格式不匹配，返回整个文本
    return text.strip()


async def _handle_locate_request(
    worker: LocateAnythingWorker,
    image: Image.Image,
    user_text: str,
    max_new_tokens: int,
    temperature: float,
) -> str:
    """
    处理 Midscene locate 请求:
    1. 从 user 消息中提取定位目标描述
    2. 使用 LocateAnything 原生 GUI 定位 prompt
    3. 解析 <box> 输出为 JSON 格式 {"bbox": [x1, y1, x2, y2], "errors": []}
    """
    phrase = _extract_find_phrase(user_text)
    logger.info(f"Locate request detected, phrase: '{phrase}', image size: {image.size}")

    # 如果图片太大，缩放到合理尺寸以节省 VRAM (LocateAnything 3B 模型限制)
    max_side = 1024
    w, h = image.size
    if max(w, h) > max_side:
        scale = max_side / max(w, h)
        new_w, new_h = int(w * scale), int(h * scale)
        image = image.resize((new_w, new_h), Image.LANCZOS)
        logger.info(f"Resized image from {w}x{h} to {new_w}x{new_h}")
        w, h = new_w, new_h

    # 使用 LocateAnything 原生 GUI 定位 prompt
    result = worker.ground_gui(
        image, phrase,
        output_type="box",
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    answer_text = result["answer"]
    logger.info(f"LocateAnything raw answer: {answer_text}")

    # 解析 <box> 标签为归一化坐标 (0-1000)
    boxes = LocateAnythingWorker.parse_boxes(answer_text, w, h)

    if not boxes:
        # 没有找到目标，返回空 bbox
        return json.dumps({"bbox": [], "errors": [f"Element '{phrase}' not found"]})

    # 取第一个 box，将像素坐标转换为 0-1000 归一化坐标
    box = boxes[0]
    x1_norm = round(box["x1"] / w * 1000)
    y1_norm = round(box["y1"] / h * 1000)
    x2_norm = round(box["x2"] / w * 1000)
    y2_norm = round(box["y2"] / h * 1000)

    # 返回 Midscene 期望的 JSON 格式
    return json.dumps({"bbox": [x1_norm, y1_norm, x2_norm, y2_norm], "errors": []})


def parse_openai_messages(messages: List[OpenAIMessage]) -> tuple:
    """从 OpenAI 格式的 messages 中提取图片、系统文本和用户文本"""
    images = []
    system_text_parts = []
    user_text_parts = []

    for msg in messages:
        if msg.role == "system":
            if isinstance(msg.content, str):
                system_text_parts.append(msg.content)
            elif isinstance(msg.content, list):
                for part in msg.content:
                    if part.type == "text" and part.text:
                        system_text_parts.append(part.text)
        else:
            if isinstance(msg.content, str):
                user_text_parts.append(msg.content)
            elif isinstance(msg.content, list):
                for part in msg.content:
                    if part.type == "text" and part.text:
                        user_text_parts.append(part.text)
                    elif part.type == "image_url" and part.image_url:
                        images.append(part.image_url.url)

    system_text = "\n".join(system_text_parts)
    user_text = "\n".join(user_text_parts)
    return images, system_text, user_text


# --- OpenAI 兼容端点 ---

@app.get("/v1/models")
async def list_models():
    """列出可用模型 (OpenAI 兼容)"""
    return {
        "object": "list",
        "data": [
            {
                "id": "LocateAnything-3B",
                "object": "model",
                "created": 1716000000,
                "owned_by": "nvidia",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def openai_chat_completions(request: OpenAIChatRequest):
    """OpenAI 兼容的 Chat Completions 端点"""
    if worker is None:
        raise HTTPException(status_code=503, detail="模型尚未加载")

    # 解析消息中的图片、系统文本和用户文本
    image_sources, system_text, user_text = parse_openai_messages(request.messages)

    if not image_sources:
        raise HTTPException(status_code=400, detail="请求中未找到图片，此模型需要图片输入")

    # 加载第一张图片 (LocateAnything 单图推理)
    try:
        image = await load_image_from_url(image_sources[0])
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"图片加载失败: {str(e)}")

    max_new_tokens = request.max_tokens or MAX_NEW_TOKENS
    temperature = request.temperature if request.temperature is not None else 0.7

    # =============================================================
    # 检测 Midscene locate 请求并转换为 LocateAnything 原生格式
    # =============================================================
    is_locate_request = _is_midscene_locate_request(system_text)
    answer = None

    if is_locate_request:
        try:
            answer = await _handle_locate_request(
                worker, image, user_text, max_new_tokens, temperature
            )
            logger.info(f"Locate request handled, answer: {answer[:200]}")
        except Exception as e:
            import traceback
            logger.error(f"Locate request failed: {e}\n{traceback.format_exc()}")
            # 返回详细错误信息，方便调试
            error_detail = f"Locate handling error: {type(e).__name__}: {str(e)}"
            return OpenAIChatResponse(
                id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                created=int(time.time()),
                model=request.model,
                choices=[
                    OpenAIChoice(
                        message={"role": "assistant", "content": json.dumps({"bbox": [], "errors": [error_detail]})},
                        finish_reason="stop",
                    )
                ],
                usage=OpenAIUsage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            )

    if answer is None:
        # 非 locate 请求或 locate 处理失败，走正常 predict 流程
        # 如果图片太大，缩放到合理尺寸以节省 VRAM
        max_side = 1024
        w, h = image.size
        if max(w, h) > max_side:
            scale = max_side / max(w, h)
            new_w, new_h = int(w * scale), int(h * scale)
            image = image.resize((new_w, new_h), Image.LANCZOS)
            logger.info(f"Resized image from {w}x{h} to {new_w}x{new_h} for predict")

        # 流式响应
        if request.stream:
            return StreamingResponse(
                stream_openai_response(worker, image, user_text, request, max_new_tokens, temperature),
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        # 非流式响应
        result = worker.predict(
            image, user_text,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
        )
        answer = result["answer"]

    # 计算 token 数
    prompt_tokens = len(worker.tokenizer.encode(user_text))
    completion_tokens = len(worker.tokenizer.encode(answer))

    return OpenAIChatResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
        created=int(time.time()),
        model=request.model,
        choices=[
            OpenAIChoice(
                message={"role": "assistant", "content": answer},
                finish_reason="stop",
            )
        ],
        usage=OpenAIUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


async def stream_openai_response(worker, image, user_text, request, max_new_tokens, temperature):
    """流式返回 OpenAI 格式的响应 (SSE)"""
    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    # 执行推理
    result = worker.predict(
        image, user_text,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
    )
    answer = result["answer"]

    prompt_tokens = len(worker.tokenizer.encode(user_text))
    completion_tokens = len(worker.tokenizer.encode(answer))

    # 将回答按 token 分块流式发送
    tokens = worker.tokenizer.tokenize(answer)
    # 如果 tokenize 结果太多，按字符分块也可以
    if not tokens:
        tokens = [answer] if answer else []

    # 逐 token 发送
    chunk_size = max(1, len(tokens) // 20)  # 大约分 20 个 chunk
    sent = 0
    for i in range(0, len(tokens), chunk_size):
        chunk_tokens = tokens[i:i + chunk_size]
        chunk_text = worker.tokenizer.convert_tokens_to_string(chunk_tokens)
        if not chunk_text:
            continue

        chunk = {
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": request.model,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": chunk_text},
                    "finish_reason": None,
                }
            ],
        }
        yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        sent += len(chunk_tokens)

    # 最终 chunk
    final_chunk = {
        "id": cmpl_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }
    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"


# ============================================================
# 启动入口
# ============================================================
if __name__ == "__main__":
    logger.info(f"=" * 60)
    logger.info(f"LocateAnything-3B 推理服务器")
    logger.info(f"模型路径: {MODEL_PATH}")
    logger.info(f"监听地址: {HOST}:{PORT}")
    logger.info(f"设备: {DEVICE}")
    logger.info(f"生成模式: {GENERATION_MODE}")
    logger.info(f"最大生成token: {MAX_NEW_TOKENS}")
    logger.info(f"=" * 60)

    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
