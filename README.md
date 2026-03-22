# 📈 Stock Market Prediction App

**ML-powered stock price prediction with insider trading intelligence.**

Uses machine learning models (Random Forest, Gradient Boosting, Logistic Regression, Ensemble Voting) combined with SEC EDGAR insider-trading analysis to predict stock price movements.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![ML](https://img.shields.io/badge/ML-scikit--learn-orange)
![Data](https://img.shields.io/badge/Data-Yahoo%20Finance%20%2B%20SEC%20EDGAR-green)

---

## 🚀 Quick Start (PyCharm EDU)

### Step 1 — Open the project
1. Open **PyCharm EDU**
2. Go to `File → Open` and select the `stock_predictor` folder
3. PyCharm will recognize it as a Python project

### Step 2 — Set up the Python interpreter
1. Go to `File → Settings → Project → Python Interpreter`
2. Click the ⚙ gear icon → **Add Interpreter → Add Local Interpreter**
3. Choose **Virtualenv Environment** → **New**
4. Select Python 3.9+ as the base interpreter
5. Click **OK**

### Step 3 — Install dependencies
Open the **Terminal** tab at the bottom of PyCharm, then run:
```bash
pip install -r requirements.txt
```

### Step 4 — Run the app
**Option A — Green play button:**
1. Open `main.py`
2. Right-click anywhere in the file
3. Click **Run 'main'**

**Option B — Terminal:**
```bash
python main.py
```

That's it! The GUI window will open.

---

## 🖥️ How to Use the App

1. **Enter a ticker symbol** (e.g., `AAPL`, `TSLA`, `MSFT`, `NVDA`)
2. **Choose a time period** (6mo, 1y, 2y, 5y, etc.)
3. **Set prediction horizon** (how many trading days ahead to predict)
4. **Click "Analyze & Predict"** and wait ~20-40 seconds

### Tabs

| Tab | What it shows |
|-----|---------------|
| **Screener** | Insider scan + filters; **Recommended picks** (top 20) auto-refreshes every 10 minutes from a random subset of the index universe |
| **Alerts** | Market-moving news feed |
| **Dashboard** | Prediction, fair value, quant analyst, news, summary |
| **Insider & Models** | Insider intelligence report + model comparison + feature importance |
| **Valuation** | Composite valuation detail |

**Screener filters** include optional **Momentum penny (Sykes-style)** — low price + momentum + RVOL/tactical heuristics (educational, not any third-party course).

---

## 🧠 How It Works

### Data Pipeline
```
Yahoo Finance (OHLCV)  ──┐
                          ├──→  Feature Engineering  ──→  ML Training  ──→  Prediction
SEC EDGAR (Form 4s)   ──┘       (30+ features)          (4 models)
```

### Features Generated (~30+)
- **Moving Averages:** SMA & EMA (5, 10, 20, 50, 200 day)
- **Bollinger Bands:** upper, lower, width, %B
- **Momentum:** RSI-14, MACD, Stochastic %K/%D, ROC, Momentum
- **Volatility:** ATR-14, 20-day rolling volatility
- **Volume:** OBV, volume ratio vs 20-day average
- **Returns:** 1-day, 5-day, 20-day percentage changes
- **Insider Signals:** buy/sell counts, net sentiment, filing frequency (7/30/90-day rolling windows)

### ML Models
| Model | Description |
|-------|-------------|
| **Random Forest** | 300 trees, max depth 12, balanced class weights |
| **Gradient Boosting** | 250 estimators, learning rate 0.05 |
| **Logistic Regression** | L2 regularized, balanced weights |
| **Ensemble (Voting)** | Soft-voting combination of all three |

### Insider Trading Analysis
The app scans SEC EDGAR Form-4 filings and Yahoo Finance insider data to detect:
- **Cluster Trades** — Multiple insiders trading within a 7-day window
- **Outsized Trades** — Transaction values >2σ above an insider's average
- **Pre-Move Trades** — Trades before significant price swings (>5%)
- **Contrarian Buys** — Insiders buying during down-trends

Each alert gets a severity score (0-100) weighted by the insider's title (C-suite and board members score highest).

### Quantitative Analyst (`quant_analyst.py`)
After you run **Search & Analyze**, the **Dashboard** includes a **Quantitative Analyst** card that synthesizes:
- **Long-term:** composite fair value vs price, valuation confidence, insider score, news stance  
- **Short-term:** ML direction + confidence, tactical tape score (RVOL, ATR%, liquidity from `tactical_metrics.py`), price vs 10-day average  
- **Stance & conflicts:** a single aggregate label plus explicit trade-offs when signals disagree  
- **News materiality:** keyword scan for earnings, legal, M&A, macro, etc.  

Use **Methodology (limits & signals)** in that card for the full explanation. **Educational only — not investment advice.**

---

## 📁 Project Structure

```
stock_predictor/
├── main.py                  ← Run this file (entry point)
├── requirements.txt         ← pip install -r requirements.txt
├── README.md
└── app/
    ├── __init__.py
    ├── data_fetcher.py      ← Yahoo Finance + SEC EDGAR data retrieval
    ├── feature_engine.py    ← Technical indicators + insider signal features
    ├── models.py            ← ML model training, evaluation, prediction
    ├── insider_tracker.py   ← Suspicious insider-trade detection
    └── gui.py               ← Tkinter GUI (Dashboard, Charts, Insider, Models)
```

---

## ⚠️ Disclaimer

This application is for **educational and research purposes only**. It does NOT constitute financial advice. Stock predictions from machine learning models are inherently uncertain. The insider-trading analysis uses automated heuristics and does NOT constitute evidence of illegal activity. Always do your own research and consult a qualified financial advisor before making investment decisions.

---

## 🔧 Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError` | Run `pip install -r requirements.txt` |
| No data for ticker | Check the ticker symbol is valid on Yahoo Finance |
| SEC data empty | Some smaller companies have few Form-4 filings; try large-cap stocks |
| Slow first run | Model training takes 15-40s depending on data size; subsequent runs are similar |
| Chart not rendering | Make sure `matplotlib` is installed and you're not in a headless environment |

---

## 🌐 Web App (Stocksie — Netlify + Render)

The app can run as a website at **https://stocksie.netlify.app** with a React frontend on Netlify and a Python API on Render.

### Run API locally
```bash
pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
Then open http://127.0.0.1:8000/docs for the API docs.

### Run frontend locally
```bash
cd frontend
npm install
npm run dev
```
Open http://localhost:5173. Set `VITE_API_URL=http://127.0.0.1:8000` in `frontend/.env` if the API runs on another port.

### Deploy to Netlify (frontend)
1. Connect the GitHub repo to Netlify.
2. Set **Base directory** to `frontend`, **Build command** to `npm run build`, **Publish directory** to `frontend/dist`.
3. Add environment variable **VITE_API_URL** = your Render backend URL (e.g. `https://stock-predictor-xxxx.onrender.com`). This is baked in at build time—if you add or change it, trigger a new deploy.
4. Deploy. If the scanner stays loading or you see "Backend not reached (got HTML)", VITE_API_URL is missing or wrong; set it and redeploy.

### Deploy to Render (backend)
1. Connect the GitHub repo to Render and create a **Web Service**.
2. Use **Root directory** = repo root (Python files at root).
3. **Build command:** `pip install -r requirements.txt`
4. **Start command:** `uvicorn api:app --host 0.0.0.0 --port $PORT`
5. Optional: use the repo’s `render.yaml` for blueprint deploy.

---

## Troubleshooting

- **"Unexpected token '<'" or "Backend not reached (got HTML)"**  
  The frontend is calling the wrong host. In **Netlify** → Site settings → Environment variables, set **VITE_API_URL** to your Render URL (e.g. `https://stock-predictor-1cxy.onrender.com`). Then trigger **Clear cache and deploy site** so the new value is baked into the build.

- **lockdown-install.js, webcomponents-ce.js, mce-autosize-textarea already defined**  
  These come from **browser extensions** or **Netlify’s deploy overlay**, not from this app. They’re safe to ignore. To avoid them, use an incognito window or disable the Netlify overlay in the Netlify dashboard.
