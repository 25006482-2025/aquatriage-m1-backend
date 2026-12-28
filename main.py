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
    except Exception as e:
        print("clean_json failed:", e, "RAW:", text[:300])
        return {}

def guess_mime(filename: str, content_type: str, default: str) -> str:
    ct = (content_type or "").lower().strip()
    if ct and ct != "application/octet-stream":
        return ct
    fn = (filename or "").lower()
    if fn.endswith(".png"):
        return "image/png"
    if fn.endswith(".webp"):
        return "image/webp"
    if fn.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if fn.endswith(".mp4"):
        return "video/mp4"
    return default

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
    # 1. Gemini 识别门牌号
    photo_bytes = await doorSign.read()
    door_mime = guess_mime(doorSign.filename, doorSign.content_type, "image/jpeg")
    print(f"[DOOR] filename={doorSign.filename}, mime={door_mime}, bytes={len(photo_bytes)}")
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
                    types.Part.from_bytes(data=photo_bytes, mime_type=door_mime),
                    ocr_prompt
                ]
            )
            print("[GEMINI RAW]", ocr_resp.text)
            ocr_data = clean_json(ocr_resp.text)
        except Exception as e:
            print("[GEMINI ERROR]", repr(e))
    else:
        print("[DOOR SKIPPED] invalid mime or empty bytes")

    # 2. 抽取视频中间帧并用 Qwen 2.5 VL 分析漏水与水损
    video_bytes = await faultVideo.read()
    video_mime = guess_mime(faultVideo.filename, faultVideo.content_type, "video/mp4")
    print(f"[VIDEO] filename={faultVideo.filename}, mime={video_mime}, bytes={len(video_bytes)}")
    leak_data = {}

    if video_mime.startswith("video/") and video_bytes:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                tmp.write(video_bytes)
                tmp_path = tmp.name

            cap = cv2.VideoCapture(tmp_path)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total_frames > 2:
                cap.set(cv2.CAP_PROP_POS_FRAMES, total_frames // 2)
            ret, frame = cap.read()
            cap.release()
            print(f"[VIDEO FRAME] total={total_frames}, read_ok={ret}")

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

                resp = requests.post(
                    HF_MODEL_URL,
                    headers={"Authorization": f"Bearer {HF_TOKEN}", "Content-Type": "application/json"},
                    json=hf_payload,
                    timeout=45
                )
                print(f"[HF STATUS] {resp.status_code} BODY={resp.text[:500]}")
                if resp.ok:
                    hf_res = resp.json()
                    raw_content = hf_res.get("choices", [{}])[0].get("message", {}).get("content", "{}")
                    leak_data = clean_json(raw_content)
        except Exception as e:
            print("[HF ERROR]", repr(e))
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)
    else:
        print("[VIDEO SKIPPED] invalid mime or empty bytes")

    # 3. 严格对应 AiDetectionResult.java 的 10 个字段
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
