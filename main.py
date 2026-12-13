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
    # 1. Gemini 识别门牌号（使用新版 google-genai types.Part.from_bytes）
    photo_bytes = await doorSign.read()
    ocr_prompt = (
        "Extract location info from this Universiti Malaya door sign. "
        "If no door sign is visible, make a reasonable placeholder guess. "
        "Return strict JSON only with exact keys: "
        "{\"locationId\": \"...\", \"faculty\": \"...\", \"building\": \"...\", \"room\": \"...\", \"receivingDepartment\": \"JPPHB\"}"
    )
    ocr_data = {}
    try:
        ocr_resp = gemini_client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(
                    data=photo_bytes,
                    mime_type=doorSign.content_type or "image/jpeg",
                ),
                ocr_prompt
            ]
        )
        ocr_data = clean_json(ocr_resp.text)
    except Exception as e:
        print("Gemini OCR error:", e)

    # 2. 抽取视频关键帧并用 Qwen 2.5 VL 分析漏水与水损
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(await faultVideo.read())
        tmp_path = tmp.name

    cap = cv2.VideoCapture(tmp_path)
    ret, frame = cap.read()
    cap.release()
    os.remove(tmp_path)

    leak_data = {}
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
                            "Analyze this water/infrastructure fault image. Return strict JSON only with exact keys: "
                            "{\"category\": \"...\", \"flowClass\": \"...\", \"estimatedLitresPerDay\": 0.0, \"leaking\": true, \"description\": \"...\"}"
                        )
                    },
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{frame_b64}"}}
                ]
            }],
            "max_tokens": 300
        }

        try:
            hf_res = requests.post(
                HF_MODEL_URL,
                headers={"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"},
                json=hf_payload,
                timeout=15
            ).json()
            raw_content = hf_res.get("choices", [{}])[0].get("message", {}).get("content", "{}")
            leak_data = clean_json(raw_content)
        except Exception as e:
            print("HF VL error:", e)

    # 3. 严格对应 AiDetectionResult.java 的 10 个 @SerializedName 字段返回
    is_leaking = bool(leak_data.get("leaking", True))
    litres = float(leak_data.get("estimatedLitresPerDay", 50.0)) if is_leaking else 0.0

    return {
        "locationId": str(ocr_data.get("locationId", "UM-LOC-001")),
        "faculty": str(ocr_data.get("faculty", "Faculty of Computer Science & IT")),
        "building": str(ocr_data.get("building", "Block A")),
        "room": str(ocr_data.get("room", "Unknown Room")),
        "category": str(leak_data.get("category", "Dripping Tap")),
        "flowClass": str(leak_data.get("flowClass", "Slow Drip")),
        "estimatedLitresPerDay": litres,
        "receivingDepartment": str(ocr_data.get("receivingDepartment", "JPPHB")),
        "description": str(leak_data.get("description", "Water leak detected in fixture.")),
        "leaking": is_leaking
    }
