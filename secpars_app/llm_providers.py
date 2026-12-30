import os
from typing import Optional, Dict, Any
import base64

# Try to import google.generativeai, but allow missing dependency
try:
    import google.generativeai as genai  # type: ignore
except Exception:
    genai = None  # type: ignore

GEMINI_AVAILABLE = genai is not None

try:
    import openai  # type: ignore
except Exception:
    openai = None  # type: ignore

OPENAI_AVAILABLE = openai is not None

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

def _fallback_response(prompt: str) -> str:
    return "LLM is not configured. Set GEMINI_API_KEY or OPENAI_API_KEY and select a model with GEMINI_MODEL or OPENAI_MODEL."

def call_gemini_text(prompt: str, system: Optional[str] = None) -> str:
    if not _ensure_gemini():
        return _fallback_response(prompt)
    try:
        model = genai.GenerativeModel(GEMINI_MODEL or "gemini-3.5-flash-lite", system_instruction=system or "")  # type: ignore
        resp = model.generate_content(prompt)
        return (getattr(resp, 'text', '') or '').strip() or "Gemini returned an empty response. Please try again."
    except Exception as exc:
        return f"Gemini request failed: {exc}"

def call_gemini_multimodal(prompt: str, images: list = None, audios: list = None, system: Optional[str] = None) -> str:
    if not _ensure_gemini():
        return _fallback_response(prompt)
    try:
        model = genai.GenerativeModel(GEMINI_MODEL or "gemini-3.5-flash-lite", system_instruction=system or "")  # type: ignore
        parts = []
        if prompt:
            parts.append(prompt)
        for img in images or []:
            parts.append({"inline_data": img})
        for au in audios or []:
            parts.append({"inline_data": au})
        resp = model.generate_content(parts)
        return (getattr(resp, 'text', '') or '').strip() or "Gemini returned an empty response. Please try again."
    except Exception as exc:
        return f"Gemini request failed: {exc}"

def answer_text(prompt: str, system: Optional[str] = None) -> str:
    professional_system = """
    You are SECPARS - Smart Energy Consumption Prediction & Recommendation System.
    Keep answers concise, professional, and grounded in the provided project context.
    """
    provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    system_prompt = system or professional_system
    if provider in ("gemini", "auto"):
        if _ensure_gemini():
            return call_gemini_text(prompt, system_prompt)
        if provider == "gemini":
            reason = "Gemini SDK is not installed." if not GEMINI_AVAILABLE else "GEMINI_API_KEY is missing or could not be applied."
            return f"Gemini is not ready: {reason}"
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if provider in ("openai", "auto") and OPENAI_AVAILABLE and openai_key:
        try:
            client = openai.OpenAI(api_key=openai_key)
            response = client.chat.completions.create(
                model=OPENAI_MODEL or "gpt-4o-mini",
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
            )
            return response.choices[0].message.content or "The LLM returned an empty response."
        except Exception as exc:
            return f"OpenAI request failed: {exc}"
    if provider not in ("auto", "gemini", "openai"):
        return f"Unsupported LLM_PROVIDER: {provider}. Use auto, gemini, or openai."
    return _fallback_response(prompt)

def answer_multimodal(prompt: str, image_bytes: Optional[bytes], image_mime: Optional[str], system: Optional[str] = None) -> str:
    if image_bytes is None:
        return answer_text(prompt, system)
    return call_gemini_multimodal(prompt, [{"mime_type": image_mime, "data": base64.b64encode(image_bytes).decode("utf-8")}], system=system)

def answer_audio(prompt: str, audio_bytes: Optional[bytes], audio_mime: Optional[str], system: Optional[str] = None) -> str:
    if audio_bytes is None:
        return answer_text(prompt, system)
    return call_gemini_multimodal(prompt, audios=[{"mime_type": audio_mime, "data": base64.b64encode(audio_bytes).decode("utf-8")}], system=system)

def get_available_models() -> Dict[str, list]:
    return {"gemini": [GEMINI_MODEL] if GEMINI_AVAILABLE and GEMINI_MODEL else []}

def test_connection() -> Dict[str, Any]:
    if not _ensure_gemini():
        return {"status": "error", "message": "Gemini not configured", "provider": "gemini"}
    try:
        result = answer_text("Reply with only: SECPARS test successful")
        if "not configured" in result.lower():
            return {"status": "error", "message": result, "provider": "gemini"}
        return {"status": "success", "provider": "gemini", "response": (result[:100] + "...") if len(result) > 100 else result}
    except Exception as e:
        return {"status": "error", "message": str(e), "provider": "gemini"}
