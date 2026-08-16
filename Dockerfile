FROM python:3.12-slim

# OpenCV, ffmpeg 등에 필요한 시스템 패키지 설치
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# requirements 먼저 복사해서 캐시 활용 (코드만 바뀌면 재설치 스킵됨)
COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

COPY . .

EXPOSE 7860

CMD ["streamlit", "run", "src/main.py", "--server.port=7860", "--server.address=0.0.0.0"]