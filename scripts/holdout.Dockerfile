ARG BASE
FROM ${BASE}
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
RUN python -m pip install --no-cache-dir numpy==2.4.4 scipy==1.17.1 h5py==3.16.0
WORKDIR /app
COPY inspect_epic.py ./
COPY exodecoder/ ./exodecoder/
ENTRYPOINT ["python", "-m", "exodecoder.holdout_role"]
