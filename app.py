import cv2
import streamlit as st
from PIL import Image
import requests
import base64
from io import BytesIO

# ---------------------- 配置 ----------------------
API_URL = "https://ark.cn-beijing.volces.com/api/v3/responses"
API_KEY = "6424e395-c345-42a9-b5e7-00fe82b7702d"
MODEL = "doubao-seed-1-6-flash-250828"

# ---------------------- Streamlit 页面设置 ----------------------
st.set_page_config(page_title="摄像头识别", layout="centered")
st.title("物体识别")

# 初始化摄像头
cap = cv2.VideoCapture(0)

# ---------------------- 图片压缩 + Base64（省TOKEN） ----------------------
def image_to_base64_low_token(frame):
    small_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    small_img = small_img.resize((128, 128))  # 超级省token
    buffered = BytesIO()
    small_img.save(buffered, format="JPEG", quality=50)
    return f"data:image/jpeg;base64,{base64.b64encode(buffered.getvalue()).decode()}"

# ---------------------- 调用 API（关思考 + 只输出结果） ----------------------
def doubao_vision_recognize(frame):
    img_base64 = image_to_base64_low_token(frame)

    headers = {
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": MODEL,
        "thinking": {"type": "disabled"},
        "input": [{
            "role": "user",
            "content": [
                {"type": "input_image", "image_url": img_base64},
                {"type": "input_text", "text": "严格只输出物体类别"}
            ]
        }]
    }

    try:
        res = requests.post(API_URL, headers=headers, json=payload, timeout=30).json()
        for output in res.get("output", []):
            if output.get("type") == "message":
                for c in output.get("content", []):
                    return c.get("text", "识别失败")
        return "无结果"
    except:
        return "识别出错"

# ---------------------- 主界面逻辑 ----------------------
frame_placeholder = st.empty()  # 画面显示区域
result_placeholder = st.empty()  # 结果显示区域
recognize_btn = st.button("点击识别", type="primary", use_container_width=True)

# 实时显示摄像头画面
while True:
    ret, frame = cap.read()
    if not ret:
        st.error("摄像头打开失败")
        break

    # 转 RGB 显示
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_placeholder.image(frame_rgb, channels="RGB", use_column_width=True)

    # 点击按钮 → 识别
    if recognize_btn:
        with st.spinner("识别中..."):
            result = doubao_vision_recognize(frame)
            result_placeholder.success(f"识别结果：{result}")
            break  # 识别完退出循环