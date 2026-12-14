# Favorita sales forecasting with a LangGraph planning team

Use the historical sales forecast to answer a practical question. If Store 44 expects a busy weekend, will a delivery arrive in time? The planner recomputes the forecast, checks stock day by day, compares a second delivery plan and exports a management brief. The original forecast explorer and retail assistant are included.

[View the example planning brief](examples/Favorita_Example_Brief.pdf) · [Inspect daily quantities](examples/store44_daily.csv)

## Start on Windows

1. Clone this repository or download and extract its ZIP. Keep the included `results` folder alongside the source files.
2. Open the project root in VS Code. Open a PowerShell or Anaconda terminal in the folder containing `start.py`.
3. Use the existing Python 3.12 Conda environment if you have one. If `favorita` does not exist, first run `conda create -n favorita python=3.12 -y`.

```powershell
conda activate favorita
python -m pip install -r requirements.txt
python start.py
```

If Conda is unavailable and `python --version` already shows Python 3.12, you can use a virtual environment without activating a PowerShell script.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe start.py
```

Open [the dashboard](http://127.0.0.1:8501) and choose **Agent planner → Run planner**. Allow the first startup time to load the model libraries. Stop both services with Ctrl+C. Subsequent runs only need the environment and `python start.py`. No Kaggle download, new training run or API key is required for the default demonstration.

## A two-minute demonstration

Leave the planner on **Store 44**, **BEVERAGES**, **16 days** and **Illustrative example**. Leave OpenAI off to reproduce the bundled example.

1. Point out the 136,030.4 forecast sales units for August 16–31, 2017. The model uses 56 days of recent history, the calendar and scheduled promotions at prediction time.
2. Explain the example inputs. The store opens with 24,000 units and expects 10,000 more on day 6. A new order takes three days to arrive. The target safety stock is 3,500 units and a pack contains 12 units.
3. Compare the three outcomes in the dashboard. August 18 is a problem because the new delivery would arrive a day too late. An earlier receipt covers approximately 298 additional sales units. Rounding to full packs increases the order by 300 units.
4. Expand **Supervisor and specialist trace** to see the decisions, then download the PDF and daily CSV. Change **Stock assumptions** to **Demand only** and run again. The supervisor skips inventory and replenishment when stock data is absent.

| Store 44 scenario | New receipt | Order units | Unmet units | Final stock |
|---|---|---:|---:|---:|
| No new order | None | 0 | 102,030.4 | 0.0 |
| Three-day lead time | Aug 19 | 105,240 | 298.0 | 3,507.6 |
| One-day lead time | Aug 17 | 105,540 | 0.0 | 3,509.6 |

These historical sales forecasts use the Favorita competition data. Stock, pack size and delivery terms in this example are hypothetical. The app never sends an order. Family totals can mix weighted and counted items. Real purchasing decisions need item-level stock, consistent units, supplier constraints and approval.

## How the agents work

A LangGraph supervisor checks which steps are eligible after each handoff. Each request starts with a fresh state. The planner has its own store, family and horizon controls. The explorer filters and chat scope remain independent.

| Specialist | What it does | Available choices |
|---|---|---|
| Forecasting | Runs the saved LightGBM model recursively for the first 7 or all 16 forecast days | Compare to a repeated week or rerun without promotions if promotions exist |
| Analysis | Compares with the previous equal-length period and flags unusual dates | Weekend and weekday averages or the three busiest dates |
| Inventory | Simulates stock at each close and measures unmet demand | Demand 10% above forecast or a two-day delay to confirmed inbound stock |
| Recommendation | Calculates the smallest whole-pack order that maintains the target buffer at each close from receipt | Delivery up to two days earlier or one extra day of average demand as a buffer |
| Reporting | Orders the evidence into a management brief with a daily table | Lead with demand, a stock plan or unusual dates when available |

A lead time of zero means delivery before opening sales on the first date. Confirmed inbound days start at 1 and include only an already scheduled receipt. Unmet demand expires each day. A later delivery cannot recover it. The planner separates any gap before the proposed delivery from the units needed afterward. The stress test measures exposure without a new order. The alternative order is evaluated against the original sales forecast.

An unusual date differs by at least 5 units and 25% from the median of the previous eight observations for that weekday. A zero historical median uses the 5-unit threshold. Flags support review and do not establish a cause. A simulation with zero promotions is a model sensitivity check.

### Local and optional AI modes

**Local rules** is the default. The graph uses deterministic routing and tool choices. LightGBM handles prediction. The PDF and CSV are generated locally.

**Use OpenAI for agent tool selection** enables language-model decisions when multiple valid tools are available. The supervisor can choose whether inventory or demand analysis goes first. Each specialist can choose a comparison, test, alternative or report focus. With the bundled example there can be six model calls in one plan. Calls may incur provider charges. The trace distinguishes each AI choice from steps fixed by prerequisites. A failed model call yields an error so you can retry with AI disabled.

To enable this mode, set a fresh `OPENAI_API_KEY` in the API process environment before starting the app. Keep keys out of source files, screenshots and chat. Replace previously exposed keys. The default model is `gpt-4o-mini`. Override `RETAIL_LLM_MODEL` with an available chat model that supports required function calls. Try the focus “Check the effect of promotions and a late incoming shipment.”

The model receives the selected store, family, horizon, focus, whether stock is present and short summaries of completed steps including calculated quantities. Local tools validate selections and compute all numbers. The model cannot issue purchases, change inputs or run arbitrary queries. Hosted model responses can vary. The automated tests use a local scripted provider for the API protocol. Live OpenAI responses were not evaluated.

## Explorer, assistant and API

**Forecast explorer** shows the saved sales totals by date, store and family. **Retail assistant** supports offline questions such as “Top 3 stores”, “Which families are expected to grow?”, “Compare stores 44 and 45”, “Weekly demand report” and `forecast for store 44 family BEVERAGES from 2017-08-16 to 2017-08-22`. Replace `forecast` with `history` for observed sales. The optional **Use language model** check box sends the question, supported query schema and date ranges to the configured provider. A validated query reads SQLite and returns its evidence.

Open [interactive API documentation](http://127.0.0.1:8000/docs) for `GET /catalog`, `POST /query`, `POST /ask` and `POST /plan`. To reproduce the example through the API while the server runs, open another PowerShell terminal in the same folder.

```powershell
$body = Get-Content -Raw .\examples\store44.json
$plan = Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/plan -ContentType 'application/json' -Body $body
$plan.trace | Format-Table -Wrap
$plan.recommendation.units
```

For separate terminals, run `python -m uvicorn api:app --host 127.0.0.1 --port 8000` in one and `python -m streamlit run dashboard.py --server.address 127.0.0.1 --server.port 8501` in the other. Both terminals need the installed environment. Set `RETAIL_API` in the dashboard terminal to connect to a different API. The combined launcher always uses the local API. The app is designed for local use.

## Results and checks

The supplied run trained on 3,000,888 sales rows through August 15, 2017, spanning 54 stores and 33 product families. The 1,782 series produce 28,512 forecast values. The competition test data contains no actual sales for the forecast dates. Performance is measured on two preceding 16-day windows, with predictions generated without access to future sales.

| Pooled store-family results on 57,024 held-out rows | RMSLE | MAE | RMSE |
|---|---:|---:|---:|
| LightGBM | 0.4147 | 67.87 | 243.53 |
| Repeat the previous week | 0.5711 | 81.91 | 310.25 |

Lower is better. The error improvement depends on aggregation level. The weekly baseline has lower pooled product-family RMSLE when sales are summed across stores. Full metrics are in `results/metrics.csv`.

Run `python verify.py` from the project folder. The 14 tests cover output integrity, validation metrics, queries, chart interactions, agent routing, missing and invalid stock, pack rounding, early shortages, a delayed inbound receipt, PDF and CSV exports, and scripted model calls. The tests use temporary local ports and require no provider key.

## Optional retraining

Obtain the [Kaggle Store Sales competition files](https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data) and extract `train.csv`, `test.csv`, `stores.csv` and `holidays_events.csv` to `data/`. The original large training CSVs are separate. The bundled results used a [public copy of the archive](https://github.com/kartikajls/Store-Sales-Time-Series-Forecasting/blob/5ccd5478d538e06f9cdeb24c76f805a9316ef0d5/store-sales-time-series-forecasting.zip). File hashes and coverage appear in `results/run.json`. The project was verified with Python 3.12, LightGBM 4.6.0, pandas 2.3.3 and NumPy 2.5.5.

```powershell
python train.py --data data --out results_new --threads 4
$env:RETAIL_RESULTS = (Resolve-Path .\results_new).Path
python verify.py
python start.py
```

Choose a fresh output directory for every run. The tests target the bundled reference values and may detect numerical differences between environments. To switch back, stop the app and run `Remove-Item Env:RETAIL_RESULTS -ErrorAction SilentlyContinue` in PowerShell. The earlier project's database lacks the planning tables.

## File guide

| File | Purpose |
|---|---|
| `start.py`, `requirements.txt` | Local launcher and dependencies |
| `train.py`, `features.py` | Training, chronological validation and shared prediction logic |
| `agents.py`, `planning_tools.py` | Supervisor, five specialists, model tool selection, validated forecast and inventory calculations |
| `api.py`, `assistant.py` | FastAPI, constrained retail queries and chat |
| `dashboard.py`, `planner_ui.py`, `brief.py` | Streamlit tabs, Plotly charts, ReportLab PDF and CSV |
| `verify.py` | End-to-end and component tests |
| `examples/` | Example API request, PDF and daily CSV |
| `results/retail.db` | SQLite forecasts, recent actuals, model features, store calendar, metrics and aggregate views |
| `results/lightgbm.txt`, `results/model.joblib` | Native runtime model and saved training estimator with category mappings |
| `results/forecast.csv`, `results/submission.csv` | Full daily grid and competition submission |
| `results/backtest.csv.gz`, `results/metrics.csv`, `results/run.json` | Held-out predictions, scores, input checksums and run metadata |
