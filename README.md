# FAU-Net Kidney CT Segmentation Service

A small web application that runs our trained FAU-Net models (kidney, tumor and cyst
segmentation, KiTS23) inside Docker. You upload one 2D CT slice in the browser, choose a
model, and get the segmentation back.

> **Research prototype. Not for medical use.** Not validated for clinical care and not a diagnosis.

## What it does

- A browser page at `http://localhost:8000` (upload a slice, pick a model, see the result).
- A REST API under the same address (`/health`, `/models`, `/predict`, interactive docs at `/docs`).
- Models (name shown on the page / internal name): **v4 FAU-ResNet34** (`fau_resnet34`, default), **v3 ResNet34-UNet** (`v3`), **v2 FAU-Net retrained** (`full_v2`), **v1 FAU-Net paper replication** (`full_cos`), `full_cos` (FAU-Net replication) plus the ablation variants
  `baseline_cos`, `cca_cos`, `cca_mff_cos`.
- Output for one slice: kidney (blue), tumor (yellow) and cyst (red) coloured on the CT, and the
  size of each part.

Planned next (not in this version): confidence, Grad-CAM heatmaps and a short summary sentence.

## Input requirements

Upload **one axial CT slice as PNG or JPG that is already windowed to the soft-tissue range
(about -100 to 300 HU)**, like the processed training slices. The service resizes it to 256 x 256.
Raw DICOM files, other CT windows, photos and slices without a kidney will give unreliable results.

## Folder layout

```text
main.py                 # entry point (uvicorn main:app)
app/
  factory.py            # builds the app, loads the models once, mounts the UI
  api/                  # /health, /models, /predict
  inference/            # preprocessing, prediction, overlay and statistics
  model/                # model.py (FAUNet) and load_model.py (loads the weights)
    weights/            # <-- put the .pt files here
  ui/                   # the browser page (plain HTML + JS)
  config/, utils/       # settings and logging
tests/                  # automated tests
docs/MODEL_CARD.md      # what the model is and its limits
Dockerfile, docker-compose.yml, requirements.txt
```

## 1. Add the weights

Copy the trained weights into `app/model/weights/` and **rename them** (every file is called
`best.pt` in Drive, so they must be renamed):

```text
app/model/weights/fau_resnet34.pt      # from runs_v3/fau_resnet34/best.pt (default model)
app/model/weights/v3.pt                # from runs_v3/resnet34unet/best.pt
app/model/weights/full_cos.pt          # from runs/full_cos/best.pt   (FAU-Net replication)
app/model/weights/baseline_cos.pt      # from runs/baseline_cos/best.pt   (optional)
app/model/weights/cca_cos.pt           # from runs/cca_cos/best.pt        (optional)
app/model/weights/cca_mff_cos.pt       # from runs/cca_mff_cos/best.pt    (optional)
```

Only the models whose file is present are loaded. At least one is required.

## 2. Run with Docker (Docker Desktop must be open)

In PowerShell, inside this folder:

```powershell
docker compose up --build
```

The first build takes several minutes (it downloads Python and PyTorch). Later starts are fast.
When you see `models_ready` in the log, open <http://localhost:8000>.

Stop it with `Ctrl+C`, or from another terminal:

```powershell
docker compose down
```

To use another port, create a `.env` file (copy `.env.example`) and set `PORT=9000`.

## 3. Try the API without the page

```powershell
curl.exe http://localhost:8000/health
curl.exe -F "image=@slice.png" -F "model=full_cos" http://localhost:8000/predict
```

`/predict` returns JSON: `classes` (pixels, percent of slice and found/not found per class),
`overlay_png` (base64 PNG, the coloured result), `mask_png` (base64 PNG of class ids:
0 background, 1 kidney, 2 tumor, 3 cyst), `processing_time` and a `disclaimer`.

`/health` returns `healthy` once at least one model is loaded, otherwise `degraded` with the reason.

## Run without Docker (optional)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn main:app --port 8000
```

(PyTorch may not install on Windows ARM64; Docker avoids this.)

## Tests

```powershell
pip install -r requirements-dev.txt
python -m pytest
```

Or inside the container image:

```powershell
docker compose run --rm --no-deps --entrypoint sh faunet-service -c "pip install pytest httpx && python -m pytest"
```

The API tests use randomly initialised weights, so they check that the service works, not accuracy.

## Troubleshooting

| Problem | What to do |
|---|---|
| `docker compose` cannot connect | Open Docker Desktop and wait until it says it is running |
| Health says `degraded` | The weights are missing or misnamed; check `app/model/weights/` and the log |
| "weights do not match this architecture" | A file was renamed to the wrong model name (e.g. baseline weights saved as `full_cos.pt`) |
| Port 8000 already in use | Set `PORT=9000` in `.env` and run again |
| Results look wrong | The slice must be windowed like the training data (see Input requirements) |
