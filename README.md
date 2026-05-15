# Pneumonia Detection (beginner stack)

Project root: `my-works/pneumonia-detection/`

| Area | Tool |
|------|------|
| Frontend | React + TypeScript (Vite 8) |
| Backend | FastAPI (`backend/main.py`) |
| ML | TensorFlow / Keras + Jupyter |
| Dataset | [Kaggle Chest X-Ray Pneumonia](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) |

## What is already set up here

- **Python 3.11** venv at `backend/venv` with packages from `backend/requirements.txt` (TensorFlow, NumPy, Pandas, Matplotlib, scikit-learn, OpenCV, Pillow, FastAPI, Uvicorn, python-multipart, Jupyter, ipykernel).
- **Node.js v22.15.0** (portable) under `.tools/node/` so you can use `node` / `npm` without Homebrew until you install a system Node.
- **Vite React+TS** app in `frontend/` with **axios**, **tailwindcss** + **@tailwindcss/vite**, and **react-icons**. `npm run build` has been verified.

Add the portable Node to your shell (or put this in `~/.zshrc` while you use this project):

```bash
export PATH="$HOME/my-works/pneumonia-detection/.tools/node/bin:$PATH"
```

If `npm install` ever fails with cache permission errors (root-owned `~/.npm`), either fix ownership:

```bash
sudo chown -R "$(whoami)" ~/.npm
```

or use a project-local cache (already used during setup):

```bash
export npm_config_cache="$HOME/my-works/pneumonia-detection/.npm-cache"
```

## VS Code (install on your Mac)

[Download VS Code](https://code.visualstudio.com/). From the Extensions view, install:

- Python (`ms-python.python`)
- Pylance (`ms-python.vscode-pylance`)
- Jupyter (`ms-toolsai.jupyter`)
- ES7+ React/Redux/React-Native snippets (`dsznajder.es7-react-js-snippets`)

Or, after **Shell Command: Install 'code' command in PATH** from the Command Palette:

```bash
code --install-extension ms-python.python ms-python.vscode-pylance ms-toolsai.jupyter dsznajder.es7-react-js-snippets
```

## Verify versions

```bash
python3 --version          # expect 3.11.x or 3.12.x
git --version
export PATH="$HOME/my-works/pneumonia-detection/.tools/node/bin:$PATH"
node -v
npm -v
```

## Backend virtual environment

```bash
cd ~/my-works/pneumonia-detection/backend
source venv/bin/activate    # Windows: venv\Scripts\activate
pip install -r requirements.txt   # already done if venv is fresh from this setup
```

## Run API (Uvicorn)

```bash
cd ~/my-works/pneumonia-detection/backend
source venv/bin/activate
uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

`GET /health` and `POST /predict` (multipart file) are stubs until you load a trained `.h5` model.

## Frontend dev server

```bash
export PATH="$HOME/my-works/pneumonia-detection/.tools/node/bin:$PATH"
cd ~/my-works/pneumonia-detection/frontend
npm run dev
```

## Jupyter

```bash
cd ~/my-works/pneumonia-detection/backend
source venv/bin/activate
jupyter notebook
```

Put training notebooks under `notebooks/` and unzip Kaggle data into `data/` (ignored by git).

## Optional: Postman

[Postman](https://www.postman.com/) for trying `POST /predict` and other routes.

## System installs you may still want

- **Node LTS** from [nodejs.org](https://nodejs.org/) or Homebrew (`brew install node`) after fixing Homebrew permissions if `brew` reported non-writable directories.
- **Postman** as above.
- **Kaggle** account + API credentials for dataset download.

Workflow: train in Jupyter → save `.h5` → load in FastAPI → React uploads image → API returns prediction → UI displays result.
