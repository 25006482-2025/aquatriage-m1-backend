import os
import json
import base64
import tempfile
import cv2
import requests
from fastapi import FastAPI, UploadFile, File, Form
from google import genai
from google.genai import types

app = FastAPI()

gemini_client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
HF_TOKEN = os.environ.get("HF_TOKEN")
HF_MODEL_URL = "https://router.huggingface.co/hf-inference/models/Qwen/Qwen2.5-VL-7B-Instruct/v1/chat/completions"

def clean_json(text: str) -> dict:
    if not text:
        return {}
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1]
        if text.endswith("```"):
            text = text.rsplit("```", 1)[0]
    try:
        return json.loads(text.strip())
    except Exception:
        return {}

@app.get("/")
def health_check():
    return {"status": "AquaTriage Module 1 Backend is running"}

@app.post("/v1/report/triage")
async def triage(
    doorSign: UploadFile = File(...),
    faultVideo: UploadFile = File(...),
    latitude: str = Form("0.0"),
    longitude: str = Form("0.0")
):
    # 1. Gemini 识别门牌号（看不出门牌或文件不是图片时，必须返回空字符串）
    photo_bytes = await doorSign.read()
    door_mime = doorSign.content_type or ""
    ocr_data = {}

    if door_mime.startswith("image/") and photo_bytes:
        ocr_prompt = (
            "Extract location info from this Universiti Malaya door sign. "
            "If the image is unreadable, unrelated, or no door sign/room number is visible, "
            "return empty strings \"\" for locationId, faculty, building, and room — do NOT guess or invent values. "
            "Return strict JSON only with exact keys: "
            "{\"locationId\": \"\", \"faculty\": \"\", \"building\": \"\", \"room\": \"\", \"receivingDepartment\": \"JPPHB\"}"
        )
        try:
            ocr_resp = gemini_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=[
                    types.Part.from_bytes(
                        data=photo_bytes,
                        mime_type=door_mime,
                    ),
                    ocr_prompt
                ]
            )
            ocr_data = clean_json(ocr_resp.text)
        except Exception as e:
            print("Gemini OCR error:", e)

    # 2. 抽取视频关键帧并用 Qwen 2.5 VL 分析漏水与水损
    video_bytes = await faultVideo.read()
    video_mime = faultVideo.content_type or ""
    leak_data = {}

    if video_mime.startswith("video/") and video_bytes:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            ret, frame = cap.read()
            cap.release()

            if ret and frame is not None:
                _, img_encoded = cv2.imencode(".jpg", frame)
                frame_b64 = base64.b64encode(img_encoded.tobytes()).decode()

                hf_payload = {
                    "model": "Qwen/Qwen2.5-VL-7B-Instruct",
                    "messages": [{
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": (
                                    "Analyze this image for water or plumbing leaks. "
                                    "If no water fault or leak is clearly visible, set category to \"\", flowClass to \"\", "
                                    "estimatedLitresPerDay to 0.0, leaking to false, and description to \"\". "
                                    "Do NOT invent a leak if none is visible. "
                                    "Return strict JSON only with exact keys: "
                                    "{\"category\": \"\", \"flowClass\": \"\", \"estimatedLitresPerDay\": 0.0, \"leaking\": false, \"description\": \"\"}"
                                )
                            },
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}}
                        ]
                    }],
                    "max_tokens": 300
                }

                hf_res = requests.post(
                    HF_MODEL_URL,
                    headers={"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"},
                    json=hf_payload,
                    timeout=45
                ).json()
                raw_content = hf_res.get("choices", [{}])[0].get("message", {}).get("content", "{}")
                leak_data = clean_json(raw_content)
        except Exception as e:
            print("HF VL error:", e)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

    # 3. 严格对应 AiDetectionResult.java 的 10 个 @SerializedName 字段（兜底全部为空/False/0）
    category = str(leak_data.get("category") or "").strip()
    is_leaking = bool(leak_data.get("leaking", False)) if category else False
    try:
        litres = float(leak_data.get("estimatedLitresPerDay", 0.0)) if is_leaking else 0.0
    except (TypeError, ValueError):
        litres = 0.0

    has_location = bool(str(ocr_data.get("locationId") or "").strip() or str(ocr_data.get("room") or "").strip())

    return {
        "locationId": str(ocr_data.get("locationId") or "").strip(),
        "faculty": str(ocr_data.get("faculty") or "").strip(),
        "building": str(ocr_data.get("building") or "").strip(),
        "room": str(ocr_data.get("room") or "").strip(),
        "category": category,
        "flowClass": str(leak_data.get("flowClass") or "").strip() if is_leaking else "",
        "estimatedLitresPerDay": litres,
        "receivingDepartment": str(ocr_data.get("receivingDepartment") or "JPPHB") if has_location else "",
        "description": str(leak_data.get("description") or "").strip(),
        "leaking": is_leaking
    }
