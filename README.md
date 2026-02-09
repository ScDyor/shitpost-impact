## Local Lightweight Dashboard Guide (Ready Dataset Only)

This guide explains **step by step** how to run the project **locally** in a **lightweight mode**:
- using an **existing SQLite database** (`trump_posts.db`),
- **without** any parsing, scraping, data collection or NLP model runs.

---

## 1. What you must already have

Before you start, make sure you already have:

- **Precomputed SQLite database**:
  - `data/trump_posts.db` — it should already contain:
    - posts (with NLP results),
    - cryptocurrency data,
    - stock index data,
    - correlation results.
- **Minimal application files** in one folder:
  - `start_dashboard.py`
  - `requirements.runtime.txt`
  - `src/` (at least:
    - `src/storage/`
    - `src/visualization/`
    - `src/nlp/topic_rules.py`
  )

How this database was originally generated is **out of scope** of this document.

---

## 2. Prerequisites on your local machine

- **Python**: 3.9 or higher
- **RAM**: 2+ GB is enough for the lightweight dashboard
- **Disk space**: enough to store `trump_posts.db` and the code
- **OS**: Linux / macOS / Windows

You do **not** need:
- Truth Social credentials
- CoinGecko or yfinance access
- Heavy NLP libraries (PyTorch, transformers, BERTopic, etc.)

---

## 3. Go to the project directory

Open a terminal and move to the folder with the lightweight app.

### Linux / macOS

```bash
cd /path/to/project
```

### Windows (PowerShell)

```powershell
cd "C:\path\to\project"   # e.g. cd "C:\Projects\Trump tariffs"
```

---

## 4. Create and activate a virtual environment

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows (PowerShell)

```powershell
python -m venv venv
.\venv\Scripts\activate
```

You should see `(venv)` at the beginning of your shell prompt.

---

## 5. Install lightweight runtime dependencies

From the project root (where `start_dashboard.py` is located):

```bash
pip install --upgrade pip
pip install -r requirements.runtime.txt
```

This installs only what is needed to **serve the dashboard**:
- Dash
- Plotly
- pandas
- numpy

---


## 6. Start the lightweight dashboard (default DB path)

With the virtual environment activated:

```bash
python start_dashboard.py --host 127.0.0.1 --port 8050
```

Open in your browser:

```text
http://127.0.0.1:8050
```

In this mode the app:
- opens the existing `trump_posts.db`,
- reads posts, crypto and stock data, correlations,
- builds the Dash dashboard,

To stop the dashboard, press `Ctrl + C` in the terminal.



## 7. Change host or port (optional)

Default values in the examples above:

- **Host**: `127.0.0.1` (only accessible from your machine)
- **Port**: `8050`

You can change them, for example:

```bash
# Different port on localhost
python start_dashboard.py --host 127.0.0.1 --port 8060

# Bind to all interfaces (access from other devices in the same network)
python start_dashboard.py --host 0.0.0.0 --port 8050
```

If you use `0.0.0.0`, open the dashboard from another device via:

```text
http://YOUR_LOCAL_IP:8050
```

---

## 8. Common issues in lightweight mode

- **Error: database file not found**  
  - Check that `data/trump_posts.db` exists or that the path in `--db` / `TRUMP_DB_PATH` is correct.

- **Dashboard port already in use (8050)**  
  - Close other Dash/Flask apps, or run on a different port:
    ```bash
    python start_dashboard.py --host 127.0.0.1 --port 8060
    ```

- **Unexpected imports of heavy libraries (e.g. `torch`)**  
  - Lightweight mode must not import full NLP modules.  
  - Use only `start_dashboard.py`, `src/storage`, `src/visualization`, `src/nlp/topic_rules.py` and `requirements.runtime.txt`.

If something still does not work, check the terminal output — most problems in this mode are caused by an incorrect DB path or a networking/port conflict.


