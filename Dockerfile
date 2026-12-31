# docker build -t robodog . && docker run robodog                                     repeats the walking test
# docker run -v "$PWD/out:/out" robodog python -m robodog.walk.watch --video /out/walk.mp4
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libegl1 libgl1 libgl1-mesa-dri libglib2.0-0 && rm -rf /var/lib/apt/lists/*
ENV MUJOCO_GL=egl
WORKDIR /robodog
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY . .
CMD ["python", "-m", "robodog.walk.evaluate"]
