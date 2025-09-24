# Python Agent Backend

Collect conference metadata (official homepage, deadlines) using an agentic search flow with OpenAI reasoning-capable models. Results are written to CSV.

Setup (uv)
- Install uv (macOS/Linux): `curl -LsSf https://astral.sh/uv/install.sh | sh`
- `cd pyagent`
- (optional) Install Python: `uv python install 3.11`
- Create + sync venv: `uv sync`
- Activate shell with venv on PATH: `uv venv activate`
- Set your OpenAI key: `export OPENAI_API_KEY=sk-...` (or put it in repo `.env`)

Usage
- Prepare your conferences CSV (see `data/conferences.sample.csv`). Required columns: `name,acronym`. Optional: `core_rank,core_year`.
- Run collection:
  - `uv run deadlines collect --input-csv data/conferences.sample.csv --output-csv output/metadata.csv --model o4-mini`
  - You can omit `--model` to use the default. Reasoning models like `o4`, `o4-mini`, or `o3` are recommended.

Alternative (pip)
- If you prefer pip/venv: see old instructions or `pip install -r requirements.txt`. uv is the recommended workflow.

Output Columns
- name, acronym, year
- homepage_url, dates_url
- abstract_deadline, submission_deadline, notification_date
- start_date, end_date, location, timezone
- confidence, source_snippet, sources (JSON array), notes

How It Works
- The agent uses tool-calling to:
  1) `web_search(query)`: find candidate sites.
  2) `fetch_url(url)`: fetch, clean and return visible text for extraction.
- The model plans which pages to open and returns a STRICT JSON object per the contract.

Notes
- The default search uses DuckDuckGo HTML. For higher reliability, consider swapping to a dedicated search API (Tavily/Bing) in `agent.py`.
- The agent caps page text length and strips scripts/styles to reduce noise.
- Date-times should be ISO-8601 if present; if date-only, the instruction suggests 23:59 AoE.
# System-Conference-Deadlines
