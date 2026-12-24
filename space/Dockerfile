FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /app
COPY --chown=user . /app
RUN pip install --no-cache-dir numpy fastapi uvicorn "gradio>=5,<6" && pip install --no-cache-dir -e .
ENV XENO_CPU_BIN=/app/xeno_infer_cpu PYTHONUNBUFFERED=1
RUN gcc -O3 -std=c11 native/xeno_infer_cpu.c -o /app/xeno_infer_cpu -lm \
 && mkdir -p /app/models && python -c "from xeno_arch.xeno_format import train_micro_xeno as t; t(open('space/corpus.txt').read(), out_path='/app/models/xeno_micro.xeno', steps=400, d_model=96, n_layers=2, n_heads=4, d_ff=192, max_seq=64)" \
 && chown -R user /app
USER user
EXPOSE 7860
CMD ["python", "space/app.py"]
