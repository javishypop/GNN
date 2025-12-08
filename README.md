# GNN

This repository includes a minimal setup to run a Colab-like IDE (JupyterLab) locally using Docker.

## Quick start (Docker)

- Build and run with Docker Compose:

```bash
docker compose up --build
```

- Open your browser at: `http://localhost:8888/lab`

The compose file mounts the repository into the container at `/home/jovyan/work`, so you can edit files locally and run notebooks in JupyterLab.

Notes:
- For local development only: the docker command disables the Jupyter token to simplify access. Do not use this configuration in untrusted networks without adding authentication.
- You can customize Python packages in `requirements.txt` and rebuild the image.

Classified 
