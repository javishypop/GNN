FROM jupyter/base-notebook:latest

# Install minimal system deps
USER root
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    build-essential \
 && rm -rf /var/lib/apt/lists/*

USER $NB_UID

# Install python packages from requirements
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Ensure JupyterLab is enabled
ENV JUPYTER_ENABLE_LAB=yes

EXPOSE 8888

WORKDIR /home/jovyan
