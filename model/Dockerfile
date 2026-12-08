# Hugging Face Spaces (Docker) 또는 아무 서버에서 모델 API 실행용
FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir timm scipy pillow numpy fastapi uvicorn lightgbm scikit-learn joblib
# risk_model.joblib 은 있으면 같이 복사된다 (없으면 /risk 가 규칙 점수로 동작)
COPY common.py risk_common.py server.py model.pt risk_model.joblib* ./
ENV MODEL_PATH=model.pt
EXPOSE 7860
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "7860"]
