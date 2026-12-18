# Radar Weather System

The system classifies city-level rainfall from national composite radar images and generates regional rainfall reports. It uses the trained VGG16 model with cumulative-area feature fusion and grouped-loss refinement.

## Quick start

Run these commands from the repository root in a Python environment with PyTorch, Torchvision, NumPy, and Pillow. Install Node.js and pnpm for the frontend.

```powershell
python -m pip install -r system/backend/requirements.lock.txt
python system/backend/manage.py migrate
pnpm --dir system/frontend install --frozen-lockfile
```

Start the backend and frontend in separate terminals from the repository root.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File system/start_backend.ps1
```

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File system/start_frontend.ps1
```

Open the [web interface](http://127.0.0.1:5173). The frontend proxies API requests to Django at `127.0.0.1:8000`. To select a different Python installation, set `RADAR_PYTHON` in the backend terminal before launching it.

## Radar inputs

- **Historical radar** — Select a city and an archived observation time. The system uses the matching frame and two preceding frames when available. To try the archived Hefei example, select city code `340100` and `2026-10-20 14:12` local time.
- **Uploaded radar** — Select a PNG or JPEG using the original 960 × 859 national radar template. The single-image inference path repeats the uploaded frame across three channels. City boundaries are aligned using `map_calibration.json`.

The report includes the model's rainfall class, the radar evidence for the selected city, and the observation time when available. The report can be downloaded as a Word document.

## Reports and configuration

The backend uses a local report template when the language model is unavailable or disabled. Set `RAINFALL_ENABLE_LLM=0` in the backend terminal to use local rules and templates. To enable the configured DeepSeek provider, supply `DEEPSEEK_API_KEY` in the backend environment.

The deployed recognition checkpoint is `model/best_accuracy.pt`, selected by `rainfall_config.json`. The training source and class order are recorded in [the model manifest](model/manifest.json). Keep `data/cities.geojson` and `map_calibration.json` for city lookup and extraction. The historical-radar feature also needs `data/weather_index.json` and `data/weather/`.

## Checks

```powershell
python -m unittest discover -s system/tests
python system/backend/manage.py test api
pnpm --dir system/frontend build
```
