# Kho-Kho Strategic AI — Vercel Web Application

This folder (`vercel_app/`) is a **ready-to-deploy Vercel web application** powered by a **Python + NumPy Serverless API** (`/api/optimize`) and an interactive dark-theme **HTML5 Canvas** frontend (`public/`).

## Folder Structure
- `vercel.json` — Vercel configuration (`outputDirectory: "public"`, 30s Python serverless timeout).
- `requirements.txt` — Minimal serverless dependency (`numpy>=1.20.0`).
- `api/optimize.py` — Vercel Python Serverless Function running the exact Kho-Kho Genetic Algorithm and fitness function.
- `core/` — Standalone NumPy-only GA core (`court_model.py`, `position_generator.py`, `fitness.py`, `genetic_algorithm.py`, `strategy_analyzer.py`).
- `public/` — Modern dark sports analytics web UI (`index.html`, `styles.css`, `app.js`).
- `dev_server.py` — Local Python server to preview and test the Vercel app on `http://127.0.0.1:3000`.

## Preview Locally (No Node.js Required)
From `C:\Users\Thiru\Desktop\aec`:
```powershell
.\.venv\Scripts\python.exe vercel_app\dev_server.py
```
Then open **http://127.0.0.1:3000** in your browser.

## Deploy to Vercel

### Option A: Deploy via GitHub + Vercel Dashboard (Easiest)
1. Push this project folder to a GitHub repository (or upload the `vercel_app` contents via GitHub web upload).
2. Log in to **https://vercel.com** → **Add New... → Project** → Import your repository.
3. In **Configure Project**:
   - Set **Framework Preset** to **Other**
   - Set **Root Directory** to `vercel_app` (if you pushed the whole `aec` folder; leave blank if you uploaded only `vercel_app` contents)
4. Click **Deploy**. Vercel automatically deploys `public/` as the frontend and `api/optimize.py` as `/api/optimize`.

### Option B: Deploy via Vercel CLI (if Node.js is installed)
```powershell
cd vercel_app
npx vercel --prod
```
