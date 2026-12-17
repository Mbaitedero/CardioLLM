# Running CardioLLM with Docker

Docker runs the whole project with one command, without installing Python or Node.js. Everything still runs on your computer: the API, the web interface and the language model (Ollama).

| Container | Image | What it does |
|---|---|---|
| `ollama` | `ollama/ollama` (official) | serves Qwen3.5 4B on the CPU |
| `ollama-pull` | `ollama/ollama` | runs once: downloads the model into a volume |
| `api` | `<user>/cardiollm-api` (built from `Dockerfile`) | FastAPI, LangGraph, ECG model, risk model, RAG index |
| `web` | `<user>/cardiollm-web` (built from `frontend/Dockerfile`) | the Next.js interface |

Two Docker volumes keep data between restarts: `ollama` (downloaded models) and `conversations` (saved chats).

## 1. Before you start

- Install **Docker Desktop** (Windows: it uses WSL 2).
- **Windows: give WSL enough memory.** Qwen3.5 4B needs about 4 GB on top of the API. Create `C:\Users\<you>\.wslconfig` with:

  ```ini
  [wsl2]
  memory=10GB
  ```

  then run `wsl --shutdown` and restart Docker Desktop.
- Copy `.env.example` to `.env` if you do not have one. The `.env` is read when the containers start and is **never** copied into an image (see `.dockerignore`). Inside Docker, `docker-compose.yml` overrides the addresses (`LLM_BASE_URL`, `API_HOST`, `CHAT_DB_PATH`), so the same `.env` works both with and without Docker.

## 2. Build and run on your computer

From the project root:

```bash
docker compose up -d --build
```

The first time:

- the API image downloads CPU-only PyTorch and the bge-small embedding model, and builds the RAG index (about 5 to 10 minutes),
- `ollama-pull` downloads Qwen3.5 4B (about 3.4 GB). Follow it with `docker compose logs -f ollama-pull`.

Then open http://localhost:3000. The API is at http://localhost:8000/docs.

**Port 3000 already used** on your computer (by another program, such as Grafana or a running `npm run dev`)? Add `WEB_PORT=3001` to your `.env`, run `docker compose up -d` again, and open http://localhost:3001 instead.

```bash
docker compose ps                 # status (api shows "healthy" when ready)
docker compose logs -f api        # API logs
docker compose down               # stop; chats and the model are kept
docker compose down -v            # stop AND delete chats and the downloaded model
```

**Already running Ollama on Windows with the model pulled?** Skip the Ollama container and use yours (no second 3.4 GB download):

```bash
# PowerShell
$env:OLLAMA_URL="http://host.docker.internal:11434/v1"; docker compose up -d --build --no-deps api web
# Git Bash
OLLAMA_URL=http://host.docker.internal:11434/v1 docker compose up -d --build --no-deps api web
```

**Groq** works the same as without Docker: the switch and the Groq settings in the interface use `GROQ_API_KEY` from your `.env`.

## 3. Push the images to Docker Hub

1. Create a free account on https://hub.docker.com (public repositories are free and unlimited).
2. Log in from a terminal (type your password or an access token yourself):

   ```bash
   docker login
   ```

3. Build the two images under your Docker Hub name and push them (replace `yourname`):

   ```bash
   # Git Bash
   export DOCKERHUB_USER=yourname
   docker compose build api web
   docker compose push api web
   ```

   ```powershell
   # PowerShell
   $env:DOCKERHUB_USER="yourname"
   docker compose build api web
   docker compose push api web
   ```

   This creates `yourname/cardiollm-api:latest` and `yourname/cardiollm-web:latest`. Add a version with `TAG`, for example `TAG=v1.0`.

Push only `api` and `web`: the Ollama image is the official one, not ours.

The images contain no secret: no `.env`, no key, no saved conversation. They do contain the trained ECG and risk models and the MedlinePlus knowledge base, which are fine to share (PTB-XL is CC BY 4.0, MedlinePlus is public).

## 4. Run with one command, no repository

The project owner publishes the recipe itself (`deploy/compose.yaml`) to Docker Hub, next to the images. This folder has no `.env`, so no key can be published:

```bash
docker compose -f deploy/compose.yaml publish muhammedjohn/cardiollm-compose:latest
```

Then anyone with Docker Desktop (Compose 2.34 or newer) starts CardioLLM with one command, from any folder:

```bash
docker compose -p cardiollm -f oci://docker.io/muhammedjohn/cardiollm-compose:latest up -d
```

Open http://localhost:3000. Compose may first list the settings it will use and ask for confirmation: answer yes. Optional settings go before the command: `GROQ_API_KEY=gsk_...` for the Groq switch, `WEB_PORT=3001` if port 3000 is busy (PowerShell: `$env:WEB_PORT="3001"` on a line before). No file stays on disk, so later commands repeat the same `-p cardiollm -f oci://...` part, for example `... down` to stop.

## 5. Run from Docker Hub with the repository (teammates, demo computer)

With the project folder (for `docker-compose.yml`) and a `.env`:

```bash
export DOCKERHUB_USER=yourname     # PowerShell: $env:DOCKERHUB_USER="yourname"
docker compose pull api web
docker compose up -d
```

Nothing is built: the images come from Docker Hub, and only Ollama downloads the model the first time.

## Notes

- **Updating the published recipe:** after changing `deploy/compose.yaml`, publish it again with the same command.

- **Speed** is the same as without Docker: the model still runs on the same CPU (about 2 minutes per answer on the team laptop).
- **API address in the browser.** The web image calls the API at `http://localhost:8000`, fixed when the image is built. To serve the app to other computers on a network, build the web image with `PUBLIC_API_URL=http://<server-ip>:8000 docker compose build web`.
- **Our fine-tuned model** (`cardiollm`, 4.9 GB GGUF) is not in the images. To use it, create it in your own Ollama with `ollama create cardiollm -f Modelfile` and run with `OLLAMA_URL` (above) and `LLM_MODEL=cardiollm`.
- **Image sizes:** API about 690 MB to download (2.8 GB unpacked, mostly PyTorch), web about 86 MB.
