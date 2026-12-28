FROM python:3.12-slim
WORKDIR /srv
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 ffmpeg \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
# CPU-only torch first: otherwise pip takes the CUDA build, several GB this server cannot use.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt
COPY backend/app/ /srv/backend/app/
COPY frontend/nti-website-ui/ /srv/frontend/nti-website-ui/
WORKDIR /srv/backend
# Peers allowed to say who the visitor is (X-Forwarded-For): this machine and Docker's networks,
# where the reverse proxy runs. Anyone else is counted by their own address. Never "*".
ENV FORWARDED_ALLOW_IPS="127.0.0.1,172.16.0.0/12"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]
