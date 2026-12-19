# -*- coding: utf-8 -*-
"""
Multimodal Course Agent - 单文件一键运行版
运行方式：
  在命令行输入：python app.py
程序会自动安装依赖、启动 Streamlit 并打开浏览器。
"""
import sys
import os
import subprocess


# =========================================================
# 引导：自动安装依赖 + 自动启动 streamlit
# =========================================================
def _is_running_in_streamlit() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx() is not None
    except Exception:
        try:
            from streamlit.runtime.scriptrunner.script_run_context import get_script_run_ctx
            return get_script_run_ctx() is not None
        except Exception:
            return False


def _bootstrap():
    required = [
        ("streamlit", "streamlit>=1.35.0"),
        ("openai", "openai>=1.30.0"),
        ("fitz", "PyMuPDF>=1.24.0"),
        ("PIL", "Pillow>=10.0.0"),
        ("cv2", "opencv-python-headless>=4.9.0"),
        ("numpy", "numpy>=1.26.0"),
        ("edge_tts", "edge-tts>=6.1.0"),
    ]
    missing = []
    for mod, pkg in required:
        try:
            __import__(mod)
        except ImportError:
            missing.append(pkg)
    if missing:
        print("首次运行，正在安装依赖，请稍候...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + missing)
    script_path = os.path.abspath(__file__)
    print("启动 Streamlit...")
    print("浏览器会自动打开 http://localhost:8501")
    print("按 Ctrl + C 或关闭本窗口可停止程序")
    subprocess.call([sys.executable, "-m", "streamlit", "run", script_path])
    sys.exit(0)


if __name__ == "__main__":
    if not _is_running_in_streamlit():
        _bootstrap()


# =========================================================
# Streamlit 页面逻辑
# =========================================================
import io
import re
import asyncio
import tempfile
from typing import List, Dict, Any

import streamlit as st

try:
    import fitz  # PyMuPDF
    from PIL import Image
    import cv2
    import numpy as np
    from openai import OpenAI
except Exception as e:
    st.error(f"依赖导入失败：{e}")
    st.stop()

try:
    import edge_tts
    HAS_EDGE_TTS = True
except Exception:
    HAS_EDGE_TTS = False


st.set_page_config(
    page_title="Multimodal Course Agent",
    page_icon="📚",
    layout="wide"
)


# =========================================================
# 配置解析：session_state -> 环境变量 -> secrets -> 默认
# =========================================================
def _resolve_api_config():
    api_key = st.session_state.get("_ui_api_key", "")
    if not api_key:
        api_key = os.getenv("XAI_API_KEY", "") or os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        try:
            api_key = st.secrets.get("XAI_API_KEY", "") or st.secrets.get("OPENAI_API_KEY", "")
        except Exception:
            pass

    base_url = st.session_state.get("_ui_base_url", "")
    if not base_url:
        base_url = os.getenv("API_BASE_URL", "")
    if not base_url:
        try:
            base_url = st.secrets.get("API_BASE_URL", "")
        except Exception:
            pass
    if not base_url:
        base_url = "https://api.x.ai/v1"

    def _get_model(name, default):
        v = os.getenv(name, "")
        if not v:
            try:
                v = st.secrets.get(name, "")
            except Exception:
                v = ""
        return v or default

    text_model = _get_model("TEXT_MODEL", "grok-2-latest")
    vision_model = _get_model("VISION_MODEL", "grok-2-vision-latest")
    audio_model = _get_model("AUDIO_MODEL", "whisper-1")
    return api_key, base_url, text_model, vision_model, audio_model


API_KEY, BASE_URL, TEXT_MODEL, VISION_MODEL, AUDIO_MODEL = _resolve_api_config()
DEMO_MODE = not bool(API_KEY)
client = OpenAI(api_key=API_KEY, base_url=BASE_URL) if not DEMO_MODE else None


# =========================================================
# 工具层
# =========================================================
def parse_pdf(file_bytes: bytes) -> str:
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    texts = []
    for i, page in enumerate(doc):
        page_text = page.get_text("text").strip()
        if page_text:
            texts.append(f"\n--- 第 {i+1} 页 ---\n{page_text}")
    doc.close()
    result = "\n".join(texts).strip()
    if not result:
        return "【提示】该PDF可能是扫描版，当前未抽取到文本层，建议接入OCR。"
    return result


def image_to_data_url(image_bytes: bytes, mime: str = "image/png") -> str:
    import base64
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def describe_image(image_bytes: bytes, mime: str = "image/png", context: str = "") -> str:
    if DEMO_MODE:
        return (
            "### 图片解析结果（演示模式）\n"
            "- 识别到课件截图/图表内容\n"
            "- 关键知识点：概念定义、公式结构、流程图关系\n"
            "- 建议复习重点：标题层级与图表结论\n"
        )
    data_url = image_to_data_url(image_bytes, mime)
    prompt = (
        "你是一个课程复习助手。请识别这张课程图片中的文字、公式和图表要点，"
        "用结构化 Markdown 输出核心知识点。"
        + (f" 上下文：{context}" if context else "")
    )
    resp = client.chat.completions.create(
        model=VISION_MODEL,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content


def transcribe_audio(audio_bytes: bytes, filename: str = "audio.mp3") -> str:
    if DEMO_MODE:
        return (
            "这是课堂录音的演示转写文本。课程重点包括：多模态输入处理、"
            "Agent动态调度工具链、长文本分块摘要以及结构化Markdown提纲导出。"
        )
    suffix = os.path.splitext(filename)[1] or ".mp3"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name
    try:
        with open(tmp_path, "rb") as f:
            transcript = client.audio.transcriptions.create(
                model=AUDIO_MODEL,
                file=f
            )
        return transcript.text if hasattr(transcript, "text") else str(transcript)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def extract_video_frames(video_bytes: bytes, max_frames: int = 20) -> List[bytes]:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name
    frames_bytes = []
    try:
        cap = cv2.VideoCapture(tmp_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total <= 0:
            return []
        indices = np.linspace(0, max(total - 1, 1), min(max_frames, total), dtype=int)
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=75)
            frames_bytes.append(buf.getvalue())
        cap.release()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
    return frames_bytes


def split_text_with_overlap(text: str, chunk_size: int = 3000, overlap: int = 300) -> List[str]:
    text = text.strip()
    if len(text) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            cut = text.rfind("\n", start, end)
            if cut > start + chunk_size // 2:
                end = cut
        chunks.append(text[start:end].strip())
        if end >= n:
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def summarize_chunk(chunk: str, idx: int, total: int) -> str:
    if DEMO_MODE:
        return f"- 片段 {idx}/{total}：包含课程核心概念、方法步骤与结论要点。"
    prompt = (
        f"这是课程材料第 {idx}/{total} 段内容。请提炼要点，输出精简 Markdown 列表，"
        "保留公式、专有名词和关键步骤，不要编造。\n\n"
        f"内容：\n{chunk}"
    )
    resp = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content


def merge_summaries(summaries: List[str], title: str = "课程复习提纲") -> str:
    merged_raw = "\n\n".join(summaries)
    if DEMO_MODE:
        return (
            f"# {title}\n\n"
            "## 一、核心概念\n"
            "- 多模态课程材料统一处理（PDF/图片/音频/视频）\n"
            "- Agent 自动判断类型并调度工具链\n\n"
            "## 二、关键技术\n"
            "- 长文本重叠分块与递归摘要\n"
            "- 视觉理解、语音转写、视频抽帧\n\n"
            "## 三、复习要点\n"
            "- 工具模块化、可扩展、可云端演示\n"
        )
    prompt = (
        "请把以下各段摘要合并、去重、归并层级，输出一份结构清晰的课程复习 Markdown 提纲。"
        "要求：一级标题、二级章节、三级要点；保留公式与关键术语；不要输出多余解释。\n\n"
        f"各段摘要：\n{merged_raw}"
    )
    resp = client.chat.completions.create(
        model=TEXT_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
    )
    return resp.choices[0].message.content


def summarize_long_text(text: str, title: str = "课程复习提纲") -> str:
    chunks = split_text_with_overlap(text)
    summaries = [summarize_chunk(c, i, len(chunks)) for i, c in enumerate(chunks, 1)]
    return merge_summaries(summaries, title)


# =========================================================
# Agent 调度层
# =========================================================
def agent_dispatch(file_bytes: bytes, filename: str) -> Dict[str, Any]:
    ext = os.path.splitext(filename)[1].lower()
    title = os.path.splitext(os.path.basename(filename))[0]

    if ext == ".pdf":
        raw_text = parse_pdf(file_bytes)
        markdown = summarize_long_text(raw_text, title)
        return {
            "type": "PDF",
            "chain": "parse_pdf -> summarize_long_text -> export_markdown",
            "raw": raw_text,
            "markdown": markdown,
        }

    if ext in [".png", ".jpg", ".jpeg", ".webp", ".bmp"]:
        mime = "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"
        desc = describe_image(file_bytes, mime)
        markdown = f"# {title}\n\n{desc}"
        return {
            "type": "图片",
            "chain": "describe_image -> export_markdown",
            "raw": desc,
            "markdown": markdown,
        }

    if ext in [".mp3", ".wav", ".m4a", ".ogg", ".flac"]:
        transcript = transcribe_audio(file_bytes, filename)
        markdown = summarize_long_text(transcript, title)
        return {
            "type": "音频",
            "chain": "transcribe_audio -> summarize_long_text -> export_markdown",
            "raw": transcript,
            "markdown": markdown,
        }

    if ext in [".mp4", ".mov", ".avi", ".mkv"]:
        frames = extract_video_frames(file_bytes, max_frames=20)
        frame_descs = []
        for i, fb in enumerate(frames, 1):
            frame_descs.append(f"### 关键帧 {i}\n" + describe_image(fb, "image/jpeg", context=title))
        merged_frames = "\n\n".join(frame_descs)
        markdown = summarize_long_text(merged_frames, title)
        return {
            "type": "视频",
            "chain": "extract_frames -> describe_image -> summarize_long_text -> export_markdown",
            "raw": f"共抽取 {len(frames)} 帧",
            "markdown": markdown,
        }

    raise ValueError(f"暂不支持的文件类型：{ext}")


# =========================================================
# 语音生成
# =========================================================
async def _edge_tts_generate(text: str, voice: str, out_path: str):
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(out_path)


def generate_speech(markdown_text: str, voice: str = "zh-CN-XiaoxiaoNeural") -> bytes:
    clean_text = re.sub(r"[#*`>\-\[\]\(\)]", "", markdown_text)
    clean_text = clean_text[:3000]
    if not HAS_EDGE_TTS or not clean_text.strip():
        return b""
    out_path = tempfile.mktemp(suffix=".mp3")
    try:
        asyncio.run(_edge_tts_generate(clean_text, voice, out_path))
        with open(out_path, "rb") as f:
            return f.read()
    finally:
        if os.path.exists(out_path):
            os.remove(out_path)


# =========================================================
# 界面
# =========================================================
st.title("📚 Multimodal Course Agent")
st.caption("多模态课程材料整理 Agent：PDF / 图片 / 音频 / 视频 -> 结构化 Markdown 复习提纲 + 语音生成")

with st.sidebar:
    st.header("⚙️ 配置")
    if "_ui_api_key" not in st.session_state:
        st.session_state["_ui_api_key"] = ""
    if "_ui_base_url" not in st.session_state:
        st.session_state["_ui_base_url"] = "https://api.x.ai/v1"

    st.text_input(
        "API Key（留空进入演示模式）",
        key="_ui_api_key",
        type="password",
        placeholder="xai-xxxx 或 sk-xxxx"
    )
    st.text_input("API Base URL", key="_ui_base_url")

    st.markdown("---")
    st.header("⚙️ 运行状态")
    if DEMO_MODE:
        st.warning("当前为演示模式：未填写 API Key，将返回示例提纲。")
    else:
        st.success(f"已连接：{BASE_URL}")

    st.markdown("**支持格式**：PDF、PNG/JPG、MP3/WAV/M4A、MP4/MOV")
    st.markdown("**工具链**：类型识别 -> 工具调度 -> 长文本分块摘要 -> Markdown 导出")


uploaded_file = st.file_uploader(
    "上传课程材料文件",
    type=["pdf", "png", "jpg", "jpeg", "webp", "mp3", "wav", "m4a", "mp4", "mov", "avi"]
)

if uploaded_file is not None:
    file_bytes = uploaded_file.getvalue()
    st.info(f"已上传：{uploaded_file.name}（{len(file_bytes)/1024:.1f} KB）")

    if st.button("🚀 启动 Agent 整理", type="primary"):
        with st.spinner("Agent 正在判断文件类型并调度工具链，请稍候..."):
            try:
                result = agent_dispatch(file_bytes, uploaded_file.name)
                st.session_state["result"] = result
            except Exception as e:
                st.error(f"处理失败：{e}")

if "result" in st.session_state:
    res = st.session_state["result"]
    st.subheader(f"识别类型：{res['type']}")
    st.code(res["chain"], language="text")

    tab1, tab2, tab3 = st.tabs(["📝 Markdown 提纲", "📄 中间提取文本", "🔊 语音生成"])
    with tab1:
        st.markdown(res["markdown"])
        st.download_button(
            "下载 Markdown 提纲",
            data=res["markdown"].encode("utf-8"),
            file_name="course_outline.md",
            mime="text/markdown",
        )
    with tab2:
        st.text_area("原始解析/转写内容", res["raw"], height=260)
    with tab3:
        voice = st.selectbox(
            "选择语音音色",
            [
                "zh-CN-XiaoxiaoNeural",
                "zh-CN-YunxiNeural",
                "zh-CN-YunjianNeural",
                "zh-CN-XiaoyiNeural",
            ],
        )
        if st.button("🎙️ 生成语音提纲"):
            with st.spinner("正在合成语音..."):
                audio_bytes = generate_speech(res["markdown"], voice)
            if audio_bytes:
                st.audio(audio_bytes, format="audio/mp3")
                st.download_button("下载语音 MP3", audio_bytes, file_name="course_outline.mp3", mime="audio/mpeg")
            else:
                st.warning("未安装 edge-tts 或文本为空，请检查网络或稍后重试。")