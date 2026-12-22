FROM python:3.12-slim
RUN python -m pip install --no-cache-dir --disable-pip-version-check pytest==9.0.3
COPY runner.py /usr/local/bin/codepilot-sandbox-runner.py
WORKDIR /work
ENTRYPOINT ["python", "-B", "/usr/local/bin/codepilot-sandbox-runner.py"]
