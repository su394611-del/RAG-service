# Builds the demo from a fixed commit of the GitHub repository. To update the Space, change REV.
FROM python:3.12-slim
ARG REV=391d7ef5d27f676949c8d157d30af140432d8fa7
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH HF_HOME=/home/user/hf GRADIO_ANALYTICS_ENABLED=False
RUN mkdir -p /home/user/app
WORKDIR /home/user/app
ADD --chown=user https://github.com/su394611-del/RAG-service/archive/${REV}.tar.gz /tmp/src.tar.gz
RUN tar xzf /tmp/src.tar.gz --strip-components=1
RUN pip install --no-cache-dir --user torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir --user -r space/requirements.txt
WORKDIR /home/user/app/space
# Downloads the model and embeds the corpus once, at build time.
RUN python build_index.py
ENV HF_HUB_OFFLINE=1
EXPOSE 7860
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--no-access-log"]
