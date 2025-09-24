import os
import typer
from rich import print
from agent import run_batch
from dotenv import load_dotenv

# Create a Typer app to allow subcommands (e.g., `deadlines collect`).
# Force a real Click Group (not single-command) by defining a callback.
app = typer.Typer(
    help="Tools for collecting conference metadata and deadlines.",
    no_args_is_help=True,
)


@app.callback()
def _root():
    """Conference metadata utilities."""
    pass


@app.command()
def collect(
    input_csv: str = typer.Option("data/conferences.sample.csv", help="Input conferences CSV"),
    output_csv: str = typer.Option("output/metadata.csv", help="Where to write collected metadata"),
    year: int = typer.Option(None, help="Target year; defaults to current year"),
    model: str = typer.Option(None, help="OpenAI model (reasoning-capable preferred)"),
    verbose: bool = typer.Option(False, help="Print detailed debug logs; includes prompts and usage"),
    workers: int = typer.Option(10, help="Max concurrent conferences to process"),
    allow_upgrade: bool = typer.Option(True, help="Allow auto-upgrade to gpt-5 when results invalid"),
):
    # Attempt to load env from repo root .env and local .env
    for path in (".env", "../.env", "../../.env"):
        if os.path.exists(path):
            load_dotenv(path)
    if not (os.getenv("OPENAI_API_KEY") or os.getenv("OpenAI_KEY")):
        print("[yellow]Warning:[/] OPENAI_API_KEY / OpenAI_KEY not set; will fail to call the API.")
    run_batch(input_csv, output_csv, year=year, model=model, verbose=verbose, workers=workers, allow_upgrade=allow_upgrade)
    print(f"[green]Done.[/] Wrote: {output_csv}")


@app.command()
def render_html(
    input_csv: str = typer.Option("output/metadata.csv", help="Input metadata CSV produced by collect"),
    output_html: str = typer.Option("output/metadata.html", help="Where to write the rendered HTML"),
    title: str = typer.Option("Conference Deadlines", help="Page title"),
):
    """Render the CSV into a standalone HTML table page."""
    import csv as _csv
    import html as _html

    if not os.path.exists(input_csv):
        print(f"[red]Error:[/] Input CSV not found: {input_csv}")
        raise typer.Exit(code=1)

    rows = []
    headers = []
    with open(input_csv, newline='', encoding='utf-8') as f:
        reader = _csv.DictReader(f)
        headers = list(reader.fieldnames or [])
        for r in reader:
            rows.append(r)

    # Ensure output directory exists
    out_dir = os.path.dirname(output_html) or "."
    os.makedirs(out_dir, exist_ok=True)

    def _cell_value(h: str, v: str):
        if h == "homepage_url" and v:
            esc = _html.escape(v)
            return f'<a href="{esc}" target="_blank" rel="noopener noreferrer">{esc}</a>'
        return _html.escape(v or "")

    # Build HTML (only show one date column: prefer deadline)
    visible_fields = [h for h in headers if h != "notification_date"]
    def _label(h: str) -> str:
        return "Date" if h == "deadline" else h
    head_cells = "".join(f"<th>{_html.escape(_label(h))}</th>" for h in visible_fields)
    body_rows = []
    for r in rows:
        tds = "".join(f"<td>{_cell_value(h, r.get(h) or '')}</td>" for h in visible_fields)
        body_rows.append(f"<tr>{tds}</tr>")

    html_doc = f"""
<!DOCTYPE html>
<html lang=\"en\">
<head>
  <meta charset=\"utf-8\" />
  <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\" />
  <title>{_html.escape(title)}</title>
  <style>
    :root {{
      --bg: #0b0f14;
      --panel: #111723;
      --text: #e6edf3;
      --muted: #9fb1c1;
      --border: #1f2a37;
      --accent: #3b82f6;
      --row: #0f1722;
      --btn-bg: #1f2937;
      --btn-hover: #243042;
      --btn-text: var(--text);
    }}
    [data-theme="light"] {{
      --bg: #f8fafc;
      --panel: #ffffff;
      --text: #0b1220;
      --muted: #475569;
      --border: #e2e8f0;
      --accent: #2563eb;
      --row: #f1f5f9;
      --btn-bg: #e2e8f0;
      --btn-hover: #cbd5e1;
      --btn-text: #0b1220;
    }}
    body {{
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font: 14px/1.5 -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, Helvetica, Arial, Apple Color Emoji, Segoe UI Emoji;
    }}
    .container {{
      max-width: 1200px;
      margin: 32px auto;
      padding: 0 16px;
    }}
    h1 {{
      font-size: 22px;
      margin: 0 0 16px 0;
    }}
    .panel {{
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 10px;
      overflow: hidden;
      box-shadow: 0 1px 2px rgba(0,0,0,.2);
    }}
    .toolbar {{
      display: flex;
      gap: 8px;
      padding: 12px;
      border-bottom: 1px solid var(--border);
      background: var(--panel);
    }}
    .btn {{
      background: var(--btn-bg);
      border: 1px solid var(--border);
      color: var(--btn-text);
      padding: 6px 10px;
      border-radius: 6px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      gap: 6px;
    }}
    .btn:hover {{
      background: var(--btn-hover);
      text-decoration: none;
    }}
    .table-wrap {{
      overflow: auto;
      max-height: 70vh;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      min-width: 800px;
    }}
    thead th {{
      position: sticky;
      top: 0;
      background: var(--panel);
      z-index: 1;
      text-align: left;
      padding: 12px;
      border-bottom: 1px solid var(--border);
      font-weight: 600;
      color: var(--muted);
    }}
    tbody td {{
      padding: 10px 12px;
      border-bottom: 1px solid var(--border);
    }}
    tbody tr:nth-child(odd) td {{
      background: var(--row);
    }}
    a {{
      color: var(--accent);
      text-decoration: none;
    }}
    a:hover {{
      text-decoration: underline;
    }}
    .meta {{
      color: var(--muted);
      font-size: 12px;
      padding: 10px 12px;
      border-top: 1px solid var(--border);
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
    }}
  </style>
  <meta name=\"robots\" content=\"noindex\" />
  <meta name=\"color-scheme\" content=\"dark light\" />
  <link rel=\"icon\" href=\"data:,\" />
</head>
<body>
  <div class=\"container\">
    <h1>{_html.escape(title)}</h1>
    <div class=\"panel\">
      <div class=\"toolbar\">
        <button class="btn" id="sortName">Sort by Name</button>
        <button class="btn" id="sortDeadline">Sort by Deadline (Upcoming First)</button>
        <button class="btn" id="toggleTheme">Toggle Theme</button>
      </div>
      <div class=\"table-wrap\">
        <table>
          <thead>
            <tr>{head_cells}</tr>
          </thead>
          <tbody>
            {''.join(body_rows)}
          </tbody>
        </table>
      </div>
      <div class="meta">
        <span>Generated by System-Conference-Deadlines</span>
        <a class="btn" href="https://github.com/paprikaw/System-Conference-Deadlines" target="_blank" rel="noopener noreferrer">GitHub</a>
      </div>
    </div>
  </div>
  <script>
  (function() {{
    // Theme handling
    const themeBtn = document.getElementById('toggleTheme');
    function applyTheme(t) {{
      document.documentElement.setAttribute('data-theme', t);
      try {{ localStorage.setItem('theme', t); }} catch(_e) {{}}
      if (themeBtn) themeBtn.textContent = t === 'dark' ? 'Switch to Light' : 'Switch to Dark';
    }}
    try {{
      const saved = localStorage.getItem('theme');
      const sysDark = window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches;
      applyTheme(saved || (sysDark ? 'dark' : 'light'));
    }} catch(_e) {{ applyTheme('dark'); }}
    if (themeBtn) themeBtn.addEventListener('click', () => {{
      const curr = document.documentElement.getAttribute('data-theme') || 'dark';
      applyTheme(curr === 'dark' ? 'light' : 'dark');
    }});

    function toLowerKeys(arr) {{ return arr.map(x => (x||'').toString().trim().toLowerCase()); }}
    const thead = document.querySelector('thead');
    const tbody = document.querySelector('tbody');
    if (!thead || !tbody) return;
    const headers = toLowerKeys(Array.from(thead.querySelectorAll('th')).map(th => th.textContent));
    const nameIdx = (() => {{
      const i1 = headers.indexOf('name');
      const i2 = headers.indexOf('title');
      return i1 !== -1 ? i1 : i2;}})();
    const deadlineIdx = (function() {{ const i1 = headers.indexOf('deadline'); const i2 = headers.indexOf('date'); return i1 !== -1 ? i1 : i2; }})();
    const notifIdx = headers.indexOf('notification_date');

    function formatDate(d) {{
      try {{
        const parts = new Intl.DateTimeFormat('en-CA', {{
          year: 'numeric', month: '2-digit', day: '2-digit'
        }}).formatToParts(d);
        const get = t => (parts.find(p => p.type === t) || {{value: ''}}).value;
        const yyyy = get('year');
        const mm = get('month');
        const dd = get('day');
        return `${{yyyy}}-${{mm}}-${{dd}}`;
      }} catch (_) {{
        return d.toISOString().slice(0,10);
      }}
    }}

    function parseDateFromCell(td) {{
      if (!td) return null;
      const raw = (td.textContent || '').trim();
      if (!raw) return null;
      const d = new Date(raw);
      if (isNaN(d.getTime())) return null;
      td.dataset.raw = raw;
      td.textContent = formatDate(d);
      return d;
    }}

    // Preprocess: compute sortable timestamps and future flags without changing display
    Array.from(tbody.querySelectorAll('tr')).forEach(tr => {{
      const tds = Array.from(tr.querySelectorAll('td'));
      if (deadlineIdx !== -1 && tds[deadlineIdx]) {{
        const d = parseDateFromCell(tds[deadlineIdx]);
        if (d) {{
          tr.dataset.deadlineMs = String(d.getTime());
          tr.dataset.isFuture = d.getTime() >= Date.now() ? '1' : '0';
        }}
      }}
      if (notifIdx !== -1 && tds[notifIdx]) {{
        parseDateFromCell(tds[notifIdx]);
      }}
    }});

    function sortByName() {{
      if (nameIdx === -1) return;
      const rows = Array.from(tbody.querySelectorAll('tr'));
      rows.sort((a,b) => {{
        const ta = (a.children[nameIdx]?.textContent || '').trim().toLowerCase();
        const tb = (b.children[nameIdx]?.textContent || '').trim().toLowerCase();
        return ta.localeCompare(tb);
      }});
      rows.forEach(r => tbody.appendChild(r));
    }}

    function sortByDeadline() {{
      const rows = Array.from(tbody.querySelectorAll('tr'));
      const isValid = r => r.dataset.deadlineMs && !isNaN(Number(r.dataset.deadlineMs));
      const future = rows.filter(r => isValid(r) && r.dataset.isFuture === '1').sort((a,b) => Number(a.dataset.deadlineMs) - Number(b.dataset.deadlineMs));
      const past = rows.filter(r => isValid(r) && r.dataset.isFuture !== '1').sort((a,b) => Number(a.dataset.deadlineMs) - Number(b.dataset.deadlineMs));
      const none = rows.filter(r => !isValid(r));
      [...future, ...past, ...none].forEach(r => tbody.appendChild(r));
    }}

    const btnName = document.getElementById('sortName');
    const btnDeadline = document.getElementById('sortDeadline');
    if (btnName) btnName.addEventListener('click', sortByName);
    if (btnDeadline) btnDeadline.addEventListener('click', sortByDeadline);
  }})();
  </script>
</body>
</html>
"""

    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html_doc)
    print(f"[green]Done.[/] Wrote: {output_html}")


def main():
    # Invoke the Typer app entrypoint
    app()


if __name__ == "__main__":
    main()
