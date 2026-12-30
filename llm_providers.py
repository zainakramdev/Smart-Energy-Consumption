import os
from typing import Optional, Dict, Any
import base64

try:
    import google.generativeai as genai  # type: ignore
    GEMINI_AVAILABLE = True
except Exception:
    genai = None  # type: ignore
    GEMINI_AVAILABLE = False

try:
    import openai  # type: ignore
    OPENAI_AVAILABLE = True
except Exception:
    openai = None  # type: ignore
    OPENAI_AVAILABLE = False

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "")

def _get_api_key() -> str:
    api_key = os.getenv("GEMINI_API_KEY", "")
    if api_key:
        return api_key
    try:
        import streamlit as st  # lazy import
        if hasattr(st, 'secrets') and 'GEMINI_API_KEY' in st.secrets:
            return st.secrets['GEMINI_API_KEY']
    except Exception:
        pass
    return ""

def _ensure_gemini() -> bool:
    if not GEMINI_AVAILABLE:
        return False
    api_key = _get_api_key()
    if not api_key:
        return False
    try:
        genai.configure(api_key=api_key)  # type: ignore
        return True
    except Exception:
        return False

def _configuration_error() -> str:
    return "LLM is not configured. Set GEMINI_API_KEY or OPENAI_API_KEY and select a model with GEMINI_MODEL or OPENAI_MODEL."

def call_gemini_text(prompt: str, system: Optional[str] = None) -> str:
    if not _ensure_gemini():
        return _configuration_error()
    try:
        model_name = GEMINI_MODEL or "gemini-3.5-flash-lite"
        model = genai.GenerativeModel(model_name, system_instruction=system or "")  # type: ignore
        resp = model.generate_content(prompt)
        return (getattr(resp, 'text', '') or '').strip() or "The LLM returned an empty response."
    except Exception as exc:
        return f"Gemini request failed: {exc}"

def call_gemini_multimodal(prompt: str, images: list = None, audios: list = None, system: Optional[str] = None) -> str:
    if not _ensure_gemini():
        return _configuration_error()
    try:
        model_name = GEMINI_MODEL or "gemini-3.5-flash-lite"
        model = genai.GenerativeModel(model_name, system_instruction=system or "")  # type: ignore
        parts = []
        if prompt:
            parts.append(prompt)
        for img in images or []:
            parts.append({"inline_data": img})
        for au in audios or []:
            parts.append({"inline_data": au})
        resp = model.generate_content(parts)
        return (getattr(resp, 'text', '') or '').strip() or "The LLM returned an empty response."
    except Exception as exc:
        return f"Gemini request failed: {exc}"

def answer_text(prompt: str, system: Optional[str] = None) -> str:
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    default_system = "You are SECPARS, a helpful AI assistant for Smart Energy Consumption Prediction and Recommendation System."
    system = system or default_system

    if provider in ("gemini", "auto") and _ensure_gemini():
        return call_gemini_text(prompt, system)

    openai_key = os.getenv("OPENAI_API_KEY", "")
    if provider in ("openai", "auto") and OPENAI_AVAILABLE and openai_key:
        try:
            client = openai.OpenAI(api_key=openai_key)
            model_name = OPENAI_MODEL or "gpt-4o-mini"
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
            )
            return response.choices[0].message.content or "The LLM returned an empty response."
        except Exception as exc:
            return f"OpenAI request failed: {exc}"

    if provider not in ("auto", "gemini", "openai"):
        return f"Unsupported LLM_PROVIDER: {provider}. Use auto, gemini, or openai."
    return _configuration_error()

def answer_multimodal(prompt: str, image_bytes: Optional[bytes], image_mime: Optional[str], system: Optional[str] = None) -> str:
    if image_bytes is None:
        return answer_text(prompt, system)
    return call_gemini_multimodal(prompt, [{"mime_type": image_mime, "data": base64.b64encode(image_bytes).decode("utf-8")}], system=system)

def answer_audio(prompt: str, audio_bytes: Optional[bytes], audio_mime: Optional[str], system: Optional[str] = None) -> str:
    if audio_bytes is None:
        return answer_text(prompt, system)
    return call_gemini_multimodal(prompt, audios=[{"mime_type": audio_mime, "data": base64.b64encode(audio_bytes).decode("utf-8")}], system=system)

def get_available_models() -> Dict[str, list]:
    return {
        "gemini": [GEMINI_MODEL] if GEMINI_AVAILABLE and GEMINI_MODEL else [],
        "openai": [OPENAI_MODEL] if OPENAI_AVAILABLE and OPENAI_MODEL else [],
    }

def test_connection() -> Dict[str, Any]:
    if not _ensure_gemini():
        return {"status": "error", "message": "Gemini not configured", "provider": "gemini"}
    try:
        result = call_gemini_text("Hello, this is a test message.")
        return {"status": "success", "provider": "gemini", "response": (result[:100] + "...") if len(result) > 100 else result}
    except Exception as e:
        return {"status": "error", "message": str(e), "provider": "gemini"}
