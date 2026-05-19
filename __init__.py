# ComfyUI custom node: Image Generation (OpenAI primary + Tencent VOD fallback)
#
# 把这个文件拷到 ComfyUI/custom_nodes/ 下重启 ComfyUI 即可加载。也可以放在一个
# 子目录里（如 ComfyUI/custom_nodes/imagegen_openai_vod/__init__.py），效果相同。
#
# 协议路由：
#   - 节点上填了 openai_base_url + openai_model → 默认走 OpenAI 兼容
#     chat/completions（OpenRouter / Kizuna 风格）。
#   - OpenAI 返回 HTTP 429 或响应文本里出现限流关键词（"rate limit" /
#     "too many requests" / "resource_exhausted" / "quota exceeded" ...）
#     时，自动 fallback 到腾讯云 VOD CreateAigcImageTask。
#   - OpenAI 没配（任一字段空）→ 直接走 VOD。
#   - OpenAI 出非 429 错误（5xx / 超时 / 协议错误）→ 直接抛出，不回落到 VOD。
#     这条规则对齐 omnivibe Go 客户端 retry.go 的语义：只有真正的限流才切到
#     fallback，其他错误说明上游本身坏了，回落只会浪费一次额度。
#
# 行为参考: services/business/drama/internal/editor/mapgenv1/llmcli/
#   image_gen.go          (OpenRouter 调用 / withRetry / Fallback dispatch)
#   image_gen_vod.go      (VOD 异步任务 + 轮询)
#   retry.go              (限流关键词字典)
#
# 依赖（在 ComfyUI 的 Python 环境里装一次）:
#   pip install tencentcloud-sdk-python-common requests pillow numpy
#   （torch / numpy / Pillow 通常已随 ComfyUI 自带）
#
# 凭据回退：
#   secret_id / secret_key 留空时回退到 TENCENTCLOUD_SECRET_ID /
#   TENCENTCLOUD_SECRET_KEY 环境变量（跟腾讯云官方工具链同名）。
#
# 参考图（img2img）:
#   ref_image_url_1/2/3 是公网可访问的 URL，最多 3 张（对齐 VOD GEM/OG 文档
#   约束）。OpenAI 路径会把它们打包成多模态 content list；VOD 路径会塞进
#   FileInfos。ComfyUI 内部 IMAGE 张量没法直接喂给两个上游，要喂张量得自己
#   先用别的节点上传到公网可拉的位置再把 URL 接进来。

import base64
import io
import json
import os
import re
import time

import numpy as np
import requests
import torch
from PIL import Image

# Tencent Cloud SDK 是**懒加载**（见 _build_vod_client / _vod_call）。
# 历史教训：之前在模块顶层硬 import tencentcloud + 失败就 raise ImportError，
# 结果只要 ComfyUI 的 Python 环境没装 SDK，整个 custom node 启动时就被 ComfyUI
# 静默跳过——UI 里完全找不到节点，控制台只有一行不显眼的报错。
# 改成 lazy import 后：只用 OpenAI 路径的用户根本不需要装 tencentcloud SDK，
# 节点也能正常注册到 UI。SDK 缺失只会在调 VOD 时报一条清晰的错。


# --- 协议常量 --------------------------------------------------------------

_VOD_SERVICE = "vod"
_VOD_VERSION = "2018-07-17"
_VOD_ENDPOINT = "vod.tencentcloudapi.com"
_ACTION_CREATE = "CreateAigcImageTask"
_ACTION_DESCRIBE = "DescribeTaskDetail"
_STATUS_FINISH = "FINISH"
_STATUS_FAIL = "FAIL"

# VOD GEM/OG 文档约束：最多 3 张参考图
_MAX_REF_IMAGES = 3

# 轮询节奏（对齐 Go 实现：起步 1.5x 退避，封顶 5s）
_POLL_BACKOFF = 1.5
_POLL_MAX_INTERVAL = 5.0

# 单张图下载超时（秒）
_DOWNLOAD_TIMEOUT_SEC = 60

# OpenAI / OpenRouter 默认单次请求超时
_DEFAULT_OPENAI_TIMEOUT_SEC = 180

# 限流词典（对齐 Go retry.go isRateLimitErr，全部小写匹配）
_RATE_LIMIT_PHRASES = (
    "rate limit",
    "too many requests",
    "resource_exhausted",
    "requestlimitexceeded",
    "limitexceeded.taskquota",
    "quota exceeded",
)

# 内联 data:image/...;base64,... 提取（OpenRouter 常见响应形态之一）
_DATA_URL_RE = re.compile(r"data:image/\w+;base64,[A-Za-z0-9+/=]+")


# --- 公共工具 --------------------------------------------------------------

class _RateLimitError(Exception):
    """OpenAI 路径命中限流时抛这个；外层捕获即触发 VOD fallback。
    其它异常（HTTP 5xx / 超时 / 解析失败）走普通错误流程，不回落。"""


def _bytes_to_tensor(data: bytes) -> torch.Tensor:
    """PNG/JPEG 字节 → ComfyUI 标准 IMAGE 张量 [1,H,W,3] float32 ∈ [0,1] RGB。"""
    img = Image.open(io.BytesIO(data)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).unsqueeze(0)


def _download_to_bytes(url: str, timeout_sec: int = _DOWNLOAD_TIMEOUT_SEC) -> bytes:
    resp = requests.get(url, timeout=timeout_sec)
    resp.raise_for_status()
    return resp.content


def _is_rate_limit_text(text: str) -> bool:
    if not text:
        return False
    t = text.lower()
    return any(p in t for p in _RATE_LIMIT_PHRASES)


def _collect_ref_urls(*urls) -> list:
    out = []
    for u in urls:
        u = (u or "").strip()
        if u:
            out.append(u)
    return out


# --- OpenAI / OpenRouter 兼容协议 ------------------------------------------

def _openai_messages(prompt: str, ref_image_urls) -> list:
    """无参考图 → text 简单形式；有参考图 → 多模态 content list（依赖上游
    网关支持多图输入；不支持的上游会返回错误，正常流程感知）。"""
    if not ref_image_urls:
        return [{"role": "user", "content": prompt}]
    content = [{"type": "text", "text": prompt}]
    for u in ref_image_urls:
        content.append({"type": "image_url", "image_url": {"url": u}})
    return [{"role": "user", "content": content}]


def _openai_body(model: str, prompt: str, ref_image_urls,
                 aspect_ratio: str, resolution: str) -> dict:
    image_config = {}
    if aspect_ratio:
        image_config["aspect_ratio"] = aspect_ratio
    if resolution:
        image_config["image_size"] = resolution
    body = {
        "model": model,
        "messages": _openai_messages(prompt, ref_image_urls),
        "modalities": ["image", "text"],
    }
    if image_config:
        body["image_config"] = image_config
    return body


def _extract_openai_image_url(data: dict) -> str:
    """从 chat/completions 响应里取第一张图 URL。兼容三种常见结构：
      1. message.images[0].image_url.url
      2. message.content 字符串里内嵌 data:image/...;base64,...
      3. message.content 数组里有 type=image_url 的 part
    """
    choices = data.get("choices") or []
    if not choices:
        raise RuntimeError(f"openai: no choices in response: {json.dumps(data)[:500]}")
    msg = (choices[0] or {}).get("message") or {}

    images = msg.get("images") or []
    if images:
        url = ((images[0] or {}).get("image_url") or {}).get("url") or ""
        if url:
            return url

    content = msg.get("content")
    if isinstance(content, str):
        m = _DATA_URL_RE.search(content)
        if m:
            return m.group(0)
    elif isinstance(content, list):
        for part in content:
            p = part or {}
            if p.get("type") == "image_url":
                url = ((p.get("image_url")) or {}).get("url") or ""
                if url:
                    return url

    raise RuntimeError(f"openai: no image url found in response: {json.dumps(data)[:500]}")


def _resolve_openai_image_url(url: str) -> bytes:
    """data: URL → base64 解码；http(s) URL → 下载。"""
    if url.startswith("data:"):
        _, _, b64 = url.partition(",")
        try:
            return base64.b64decode(b64)
        except Exception as e:
            raise RuntimeError(f"openai: decode data url base64: {e}") from e
    return _download_to_bytes(url)


def _call_openai(base_url: str, model: str, api_key: str, timeout_sec: int,
                 prompt: str, ref_image_urls,
                 aspect_ratio: str, resolution: str):
    """POST {base_url}/chat/completions 兼容 OpenRouter/Kizuna 风格图像生成。
    返回 (image_bytes, upstream_url_for_log)。
      - 429 / 限流词命中 → 抛 _RateLimitError（外层切 VOD）
      - 其他失败 → 抛 RuntimeError（不回落）
    """
    endpoint = base_url.rstrip("/") + "/chat/completions"
    body = _openai_body(model, prompt, ref_image_urls, aspect_ratio, resolution)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    try:
        resp = requests.post(
            endpoint, json=body, headers=headers,
            timeout=timeout_sec or _DEFAULT_OPENAI_TIMEOUT_SEC,
        )
    except requests.exceptions.RequestException as e:
        # 网络错误归入普通失败（不回落）：网关坏了 VOD 也救不了下一次。
        raise RuntimeError(f"openai: request to {endpoint}: {e}") from e

    body_preview = (resp.text or "")[:500]
    if resp.status_code == 429 or _is_rate_limit_text(body_preview):
        raise _RateLimitError(
            f"openai: rate limited (status={resp.status_code}): {body_preview}"
        )
    if not (200 <= resp.status_code < 300):
        raise RuntimeError(f"openai: API status {resp.status_code}: {body_preview}")

    try:
        data = resp.json()
    except ValueError as e:
        raise RuntimeError(
            f"openai: decode response: {e}, body={body_preview}"
        ) from e

    upstream_url = _extract_openai_image_url(data)
    img_bytes = _resolve_openai_image_url(upstream_url)
    # data: URL 全量返回给上层会撑爆日志/UI，对外只暴露占位符（对齐 Go 的
    # RedactDataURL 行为）。
    safe_upstream = (
        "data:<inline base64 omitted>"
        if upstream_url.startswith("data:")
        else upstream_url
    )
    return img_bytes, safe_upstream


# --- VOD 协议（腾讯云 AIGC 图像）------------------------------------------

def _build_vod_client(secret_id: str, secret_key: str, region: str):
    """构造 VOD CommonClient。**lazy import** SDK：让纯 OpenAI 用户不用装
    tencentcloud-sdk-python-common 也能注册节点。"""
    try:
        from tencentcloud.common import credential
        from tencentcloud.common.common_client import CommonClient
        from tencentcloud.common.profile.client_profile import ClientProfile
        from tencentcloud.common.profile.http_profile import HttpProfile
    except ImportError as exc:
        raise RuntimeError(
            "VOD path needs tencentcloud-sdk-python-common. Install with: "
            "pip install tencentcloud-sdk-python-common  "
            "(only required when actually using the VOD fallback; OpenAI-only "
            "workflows don't need this dependency.)"
        ) from exc

    cred = credential.Credential(secret_id, secret_key)
    profile = ClientProfile()
    profile.httpProfile = HttpProfile()
    profile.httpProfile.endpoint = _VOD_ENDPOINT
    profile.httpProfile.reqMethod = "POST"
    profile.signMethod = "TC3-HMAC-SHA256"
    return CommonClient(
        _VOD_SERVICE, _VOD_VERSION, cred, region or "", profile=profile
    )


def _to_file_infos(urls) -> list:
    out = []
    for u in urls or []:
        u = (u or "").strip()
        if not u:
            continue
        out.append({"Type": "Url", "Url": u})
        if len(out) >= _MAX_REF_IMAGES:
            break
    return out


def _build_output_config(aspect_ratio: str, resolution: str) -> dict:
    """强制 StorageMode=Temporary：ComfyUI 用完图就丢，腾讯侧不需要长期持有。"""
    cfg = {"StorageMode": "Temporary"}
    aspect_ratio = (aspect_ratio or "").strip()
    resolution = (resolution or "").strip()
    if aspect_ratio:
        cfg["AspectRatio"] = aspect_ratio
    if resolution:
        cfg["Resolution"] = resolution
    return cfg


def _vod_call(client, action: str, params: dict) -> dict:
    # 走到这里说明 _build_vod_client 已经成功 import 过 SDK；这里 import 拿
    # exception 类只是为了能精确捕获，不存在二次失败的风险。
    from tencentcloud.common.exception.tencent_cloud_sdk_exception import (
        TencentCloudSDKException,
    )

    try:
        raw = client.call(action, params)
    except TencentCloudSDKException as e:
        raise RuntimeError(
            f"vod: {action} error {getattr(e, 'code', '')}: "
            f"{(getattr(e, 'message', '') or '')[:200]}"
        ) from e
    except Exception as e:
        raise RuntimeError(f"vod: {action} call failed: {e}") from e

    # 不同 SDK 版本 call() 返回类型不一样（bytes / str / dict 都见过），归一
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8")
    if isinstance(raw, str):
        try:
            resp = json.loads(raw)
        except (TypeError, ValueError) as e:
            raise RuntimeError(f"vod: decode {action}: {e}, body={raw[:500]}") from e
    elif isinstance(raw, dict):
        resp = raw
    else:
        raise RuntimeError(f"vod: unexpected {action} response type {type(raw).__name__}")

    inner = resp.get("Response") if isinstance(resp, dict) else None
    if not isinstance(inner, dict):
        inner = resp if isinstance(resp, dict) else {}
    err = inner.get("Error") or {}
    if err.get("Code"):
        raise RuntimeError(
            f"vod: {action} error {err.get('Code')}: "
            f"{(err.get('Message') or '')[:200]}"
        )
    return inner


def _create_vod_task(client, sub_app_id, model_name, model_version,
                     prompt, file_infos, output_config) -> str:
    params = {
        "ModelName": model_name,
        "Prompt": prompt,
        "OutputConfig": output_config,
    }
    if sub_app_id:
        params["SubAppId"] = int(sub_app_id)
    if model_version:
        params["ModelVersion"] = model_version
    if file_infos:
        params["FileInfos"] = file_infos
    inner = _vod_call(client, _ACTION_CREATE, params)
    task_id = (inner.get("TaskId") or "").strip()
    if not task_id:
        raise RuntimeError(f"vod: empty TaskId in response: {json.dumps(inner)[:500]}")
    return task_id


def _describe_vod_task(client, task_id: str, sub_app_id) -> dict:
    params = {"TaskId": task_id}
    if sub_app_id:
        params["SubAppId"] = int(sub_app_id)
    inner = _vod_call(client, _ACTION_DESCRIBE, params)
    task = inner.get("AigcImageTask")
    if not task:
        raise RuntimeError(
            f"vod: AigcImageTask is nil, task_type={inner.get('TaskType')} "
            f"status={inner.get('Status')}"
        )
    return task


def _poll_vod_until_finish(client, task_id, sub_app_id,
                           interval, timeout) -> dict:
    interval = float(interval) if interval and interval > 0 else 1.5
    timeout = float(timeout) if timeout and timeout > 0 else 120.0
    deadline = time.monotonic() + timeout
    cur = interval
    while True:
        task = _describe_vod_task(client, task_id, sub_app_id)
        status = (task.get("Status") or "").upper()
        if status == _STATUS_FINISH:
            err_code = int(task.get("ErrCode") or 0)
            if err_code != 0:
                raise RuntimeError(
                    f"vod: task failed, err_code={err_code} "
                    f"msg={(task.get('Message') or '')[:200]}"
                )
            return task
        if status == _STATUS_FAIL:
            raise RuntimeError(
                f"vod: task FAIL, err_code={task.get('ErrCode')} "
                f"msg={(task.get('Message') or '')[:200]}"
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"vod: poll timeout after {timeout}s, task_id={task_id} "
                f"last_status={status}"
            )
        time.sleep(min(cur, remaining))
        cur = min(cur * _POLL_BACKOFF, _POLL_MAX_INTERVAL)


def _pick_vod_output_url(task: dict) -> str:
    for fi in (task.get("Output") or {}).get("FileInfos") or []:
        url = (fi.get("FileUrl") or "").strip()
        if url:
            return url
    return ""


def _call_vod(secret_id: str, secret_key: str, region: str,
              sub_app_id, model_name: str, model_version: str,
              prompt: str, ref_image_urls,
              aspect_ratio: str, resolution: str,
              poll_interval_sec, poll_timeout_sec):
    """完整 VOD pipeline：create → poll → 拿临时 URL → 下载 bytes。
    所有 VOD 参数校验集中在这里，OpenAI 路径成功时根本不会触发。
    返回 (image_bytes, upstream_url)。"""
    if not secret_id or not secret_key:
        raise ValueError(
            "VOD: SecretID/SecretKey 必填——节点输入或 "
            "TENCENTCLOUD_SECRET_ID / TENCENTCLOUD_SECRET_KEY 环境变量"
        )
    if not int(sub_app_id or 0):
        raise ValueError("VOD: sub_app_id 必填且非零")
    model_name = (model_name or "").strip()
    if not model_name:
        raise ValueError("VOD: model_name 必填（如 GEM / Jimeng / Hunyuan）")

    client = _build_vod_client(secret_id, secret_key, region)
    file_infos = _to_file_infos(ref_image_urls)
    output_config = _build_output_config(aspect_ratio, resolution)
    task_id = _create_vod_task(
        client, sub_app_id, model_name,
        (model_version or "").strip(),
        prompt, file_infos, output_config,
    )
    print(
        f"[vod-aigc] task_id={task_id} model={model_name}/{model_version} "
        f"aspect={aspect_ratio} res={resolution} refs={len(file_infos)} submitted"
    )
    task = _poll_vod_until_finish(
        client, task_id, sub_app_id, poll_interval_sec, poll_timeout_sec,
    )
    upstream_url = _pick_vod_output_url(task)
    if not upstream_url:
        raise RuntimeError(
            f"vod: no output url, task_id={task_id} "
            f"status={task.get('Status')} err_code={task.get('ErrCode')}"
        )
    return _download_to_bytes(upstream_url), upstream_url


# --- ComfyUI 节点 ----------------------------------------------------------

_ASPECT_CHOICES = ["", "16:9", "9:16", "1:1", "4:3", "3:4", "3:2", "2:3"]
_RESOLUTION_CHOICES = ["", "1K", "2K", "4K"]


class TencentVODAIGCImage:
    """图像生成节点（OpenAI 兼容协议主用 + 腾讯 VOD AIGC 限流降级）。

    路由规则：
      1. openai_base_url + openai_model 都填了 → 默认走 OpenAI chat/completions。
      2. OpenAI 命中 429 / 限流词 → 自动 fallback 到 VOD。
      3. OpenAI 没配（任一字段空）→ 直接走 VOD。
      4. OpenAI 出非 429 错误 → 直接抛出，不回落（避免在坏掉的上游和限流耗
         尽的备用之间反复浪费配额）。

    输出三元组:
      image           ComfyUI 标准 IMAGE 张量
      upstream_url    上游临时 URL（data: 形态会脱敏成占位符）
      used_protocol   "openai" / "vod" / "vod_fallback"
    """

    CATEGORY = "image/generation"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "STRING", "STRING")
    RETURN_NAMES = ("image", "upstream_url", "used_protocol")

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "aspect_ratio": (_ASPECT_CHOICES, {"default": "16:9"}),
                "resolution": (_RESOLUTION_CHOICES, {"default": ""}),
                # ↓ VOD 默认参数（OpenAI 未配时直接当主用；否则作为 fallback）
                "model_name": ("STRING", {"default": "GEM"}),
                "model_version": ("STRING", {"default": "3.0"}),
                "sub_app_id": ("INT", {
                    "default": 0, "min": 0, "max": 2**31 - 1,
                }),
                "poll_interval_sec": ("FLOAT", {
                    "default": 1.5, "min": 0.2, "max": 30.0, "step": 0.1,
                }),
                "poll_timeout_sec": ("INT", {
                    "default": 120, "min": 5, "max": 1800,
                }),
            },
            "optional": {
                # ---- OpenAI primary（留空两个字段即跳过，直接走 VOD）----
                "openai_base_url": ("STRING", {"default": ""}),
                "openai_model": ("STRING", {"default": ""}),
                "openai_api_key": ("STRING", {"default": ""}),
                "openai_timeout_sec": ("INT", {
                    "default": _DEFAULT_OPENAI_TIMEOUT_SEC,
                    "min": 5, "max": 1800,
                }),
                # ---- VOD 凭据 ----
                "secret_id": ("STRING", {"default": ""}),
                "secret_key": ("STRING", {"default": ""}),
                "region": ("STRING", {"default": ""}),
                # ---- 参考图（两条协议共用）----
                "ref_image_url_1": ("STRING", {"default": "", "multiline": False}),
                "ref_image_url_2": ("STRING", {"default": "", "multiline": False}),
                "ref_image_url_3": ("STRING", {"default": "", "multiline": False}),
            },
        }

    def generate(self,
                 prompt, aspect_ratio, resolution,
                 model_name, model_version, sub_app_id,
                 poll_interval_sec, poll_timeout_sec,
                 openai_base_url="", openai_model="", openai_api_key="",
                 openai_timeout_sec=_DEFAULT_OPENAI_TIMEOUT_SEC,
                 secret_id="", secret_key="", region="",
                 ref_image_url_1="", ref_image_url_2="", ref_image_url_3=""):
        prompt = (prompt or "").strip()
        if not prompt:
            raise ValueError("ImageGen: prompt 不能为空")

        ref_urls = _collect_ref_urls(
            ref_image_url_1, ref_image_url_2, ref_image_url_3
        )

        # 1. OpenAI primary（如果配置完整）
        openai_base_url = (openai_base_url or "").strip()
        openai_model = (openai_model or "").strip()
        use_openai = bool(openai_base_url and openai_model)
        rate_limited = False
        if use_openai:
            try:
                img_bytes, upstream = _call_openai(
                    openai_base_url, openai_model,
                    (openai_api_key or "").strip(),
                    int(openai_timeout_sec),
                    prompt, ref_urls, aspect_ratio, resolution,
                )
                print(f"[imagegen] openai ok model={openai_model}")
                return (_bytes_to_tensor(img_bytes), upstream, "openai")
            except _RateLimitError as e:
                rate_limited = True
                print(
                    f"[imagegen] openai rate limited, falling back to VOD: {e}"
                )
            # 其他异常不捕获——按"只在 429 才回落"的规则直接抛出

        # 2. VOD（fallback 或 primary）
        secret_id = (secret_id or "").strip() or os.environ.get(
            "TENCENTCLOUD_SECRET_ID", ""
        )
        secret_key = (secret_key or "").strip() or os.environ.get(
            "TENCENTCLOUD_SECRET_KEY", ""
        )
        img_bytes, upstream = _call_vod(
            secret_id=secret_id,
            secret_key=secret_key,
            region=(region or "").strip(),
            sub_app_id=sub_app_id,
            model_name=model_name,
            model_version=model_version,
            prompt=prompt,
            ref_image_urls=ref_urls,
            aspect_ratio=aspect_ratio,
            resolution=resolution,
            poll_interval_sec=poll_interval_sec,
            poll_timeout_sec=poll_timeout_sec,
        )
        protocol_tag = "vod_fallback" if rate_limited else "vod"
        print(f"[imagegen] {protocol_tag} ok")
        return (_bytes_to_tensor(img_bytes), upstream, protocol_tag)


# ComfyUI 加载入口：必须导出这两个 dict
NODE_CLASS_MAPPINGS = {
    "TencentVODAIGCImage": TencentVODAIGCImage,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "TencentVODAIGCImage": "Image Gen (OpenAI → VOD fallback)",
}

# 启动时打一行到 ComfyUI 控制台，方便用户一眼确认节点是否被加载（"我 UI 里找
# 不到这个节点"的排查第一步）。
print(
    "[comfyui_vod_image_gen] loaded: "
    "Image Gen (OpenAI → VOD fallback) "
    "[image/generation > TencentVODAIGCImage]"
)
