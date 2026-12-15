# AI-Powered Research & Content Creation Crew

A web app where a user enters a topic (for example, *Impact of Artificial Intelligence in Healthcare*) and a crew of five CrewAI agents produces a complete, reviewed article package:

| Agent | Responsibility |
|---|---|
| **Research Agent** | Collects key findings, examples, risks and open questions |
| **Content Strategist** | Defines the target audience, angle and section outline |
| **Content Writer** | Writes a structured article from the research and outline |
| **Editor & Fact-Checker** | Reviews clarity, grammar and consistency; checks claims against the research |
| **SEO Agent** | Produces an SEO title, meta description, keywords and suggested headings |

The output is shown in tabbed panels, can be copied, and can be downloaded as a Markdown report.

## Features

- Modern dark, glassmorphism UI with animated progress across each agent
- Works offline in **demo mode** (no API key needed) so you can try the UI immediately
- Live mode powered by CrewAI and Groq (or OpenAI)
- Input validation and readable error messages
- Automated tests with pytest
- CI/CD with GitHub Actions: test, build a Docker image, and deploy on approved merges to `main`

## Project structure

```
content-crew/
├── app.py                    # Flask routes and API
├── crew_pipeline.py          # CrewAI agents, tasks and demo mode
├── templates/index.html      # Main page
├── static/style.css          # Styling
├── static/app.js             # Frontend logic
├── tests/test_app.py         # Automated tests
├── requirements.txt
├── Dockerfile
├── .github/workflows/ci-cd.yml
├── .env.example
└── README.md
```

## Run locally

Requirements: Python 3.10 to 3.12.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # then add your key (optional)
python app.py
```

Open http://localhost:5000.

Without a key the app runs in demo mode. To enable live AI output, set `GROQ_API_KEY` in `.env` (free keys are available at console.groq.com). You can also set `MODEL_NAME`, for example `groq/llama-3.1-8b-instant`, or use `OPENAI_API_KEY` with `MODEL_NAME=gpt-4o-mini`.

## Run tests

```bash
pytest -v
```

The tests run in demo mode, so they never call a paid API.

## Run with Docker

```bash
docker build -t content-crew .
docker run -p 5000:5000 --env-file .env content-crew
```

## API

`POST /api/generate`

```json
{ "topic": "Impact of Artificial Intelligence in Healthcare" }
```

Response (abbreviated):

```json
{
  "topic": "...",
  "mode": "live",
  "generated_at": "2026-12-15T10:00:00+00:00",
  "research": "...", "outline": "...", "article": "...",
  "review": "...", "seo": "...", "report": "..."
}
```

`GET /health` returns service status.

## CI/CD pipeline

The workflow in `.github/workflows/ci-cd.yml` runs in three stages:

1. **Test** runs on every push and pull request to `main`: installs dependencies, runs pytest, and performs a smoke test.
2. **Build** builds the Docker image, but only after tests pass.
3. **Deploy** runs only on pushes to `main` (that is, after a pull request is reviewed and merged). It triggers a Render deploy hook.

To enable deployment:

1. Create a Web Service on [Render](https://render.com) from this repository, using the Docker runtime.
2. Copy its **Deploy Hook** URL.
3. In GitHub, go to **Settings → Secrets and variables → Actions** and add `RENDER_DEPLOY_HOOK`.
4. Optionally, enable branch protection on `main` requiring a pull request and passing checks. This ensures only approved code reaches production.

## Deploying to another host

The Docker image listens on `$PORT` (default 5000), so it runs on Railway, Fly.io, Google Cloud Run, or any container host. Set `GROQ_API_KEY` as an environment variable on the host.
