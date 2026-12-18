# AGS-VSFNet Radar Rainfall Classification

AGS-VSFNet combines visual features from three consecutive radar frames with reflectivity-area statistics from the current frame. It classifies light rain, moderate rain, heavy rain, rainstorm, and severe rainstorm. The companion system uses historical observations and structured classification results to produce regional rainfall reports.

[Quick start](#quick-start) | [Environment and data](#environment-and-data) | [Comparison experiments](#comparison-experiments) | [Ablation experiments](#ablation-experiments) | [Run the web system](#run-the-web-system) | [Results](#results)

## Quick start

Run these PowerShell commands from the project root after preparing the environment, dataset, or deployment weights. Use a fresh `--name` for every training run.

### Comparison experiments

Start the five baselines from Table 5. The AGS-VSFNet command is in the ablation section below.

```powershell
$Py = 'E:/anaconda/envs/radar_yolo26/python.exe'
$Data = 'processed_rainfall_dataset_temporal3'

& $Py rainfall_classification/train.py --experiment baseline_m --data $Data --name yolo26m_quick_seed0 `
  --epochs 80 --patience 20 --dropout 0.2 --weight-decay 0.0005 --device 0
if ($LASTEXITCODE -ne 0) { throw 'YOLO26m training failed' }

foreach ($Model in @('resnet50', 'mobilenetv3', 'densenet121', 'vgg16_small')) {
    & $Py rainfall_classification/train_comparison.py --model $Model --data $Data `
      --name "comparison_${Model}_quick_seed0" --device 0
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $Model" }
}
```

### Ablation experiments

Train the vision-only, statistics-only, and fusion models. Then fine-tune AGS-VSFNet from the fusion checkpoint.

```powershell
$Py = 'E:/anaconda/envs/radar_yolo26/python.exe'
$Data = 'processed_rainfall_dataset_temporal3'

foreach ($Mode in @('vgg', 'stats', 'fusion')) {
    & $Py rainfall_classification/train_vgg_area_fusion.py --mode $Mode --data $Data --name "area_${Mode}_quick_seed0" --device 0
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $Mode" }
}

$Fusion = 'rainfall_classification/runs/area_fusion_quick_seed0/weights/best.pt'
& $Py rainfall_classification/train_area_warning_refine.py --checkpoint $Fusion --data $Data `
  --name area_refine_group_quick_seed0 --group-weight 0.05 --fn-cost 1.5 --fp-cost 1.0 --epochs 20 --device 0
```

### Web system

Run the backend and frontend in separate PowerShell windows from the project root.

```powershell
# Terminal 1
$env:RADAR_PYTHON = 'E:/anaconda/envs/radar_yolo26/python.exe'
powershell -NoProfile -ExecutionPolicy Bypass -File system/start_backend.ps1
```

```powershell
# Terminal 2
powershell -NoProfile -ExecutionPolicy Bypass -File system/start_frontend.ps1
```

Open the workbench or check the backend status. [Web workbench](http://127.0.0.1:5173/) | [Backend health](http://127.0.0.1:8000/api/health/)

## Environment and data

The commands use PowerShell and a Python environment with PyTorch, Torchvision, and Ultralytics. Adjust the interpreter path to your installation. `--device 0` selects the first CUDA GPU.

```powershell
$Py = 'E:/anaconda/envs/radar_yolo26/python.exe'
```

The official dataset is `processed_rainfall_dataset_temporal3/` at the project root. It contains 8,500 RGB radar tiles of 40 x 40 pixels, with 5,950 training tiles and 1,275 each for validation and testing. Channels R, G, and B encode the two preceding frames and the current frame. The class directories are `Xiaoyu`, `Zhongyu`, `Dayu`, `Baoyu`, and `Dabaoyu`.

Tiles use a 20-pixel stride. Each label is determined by the highest reflectivity threshold for which the current frame has at least 5% cumulative coverage.

For the detailed experiment commands below, enter the classification directory from the project root.

```powershell
Set-Location rainfall_classification
$Data = '../processed_rainfall_dataset_temporal3'
```

## Comparison experiments

Table 5 compares YOLO26m, ResNet50, MobileNetV3-Large, DenseNet121, VGG16-small, and AGS-VSFNet. Train and evaluate AGS-VSFNet using the ablation commands below.

### YOLO26m baseline

The initialization checkpoint is `weights/yolo26m-cls.pt`. Use the following options to reproduce the retained baseline configuration. [Original experiment parameters](runs/baseline_yolo26m_temporal3_seed0/experiment.json)

```powershell
& $Py train.py --experiment baseline_m --data $Data --name yolo26m_repro_seed0 `
  --epochs 80 --patience 20 --batch 16 --workers 4 --device 0 --seed 0 `
  --imgsz 224 --lr0 0.001 --weight-decay 0.0005 --dropout 0.2
if ($LASTEXITCODE -ne 0) { throw 'YOLO26m training failed' }

foreach ($Split in @('val', 'test')) {
    & $Py evaluate.py --model runs/yolo26m_repro_seed0/weights/best.pt --data $Data --split $Split --device 0
}
```

### ResNet50, MobileNetV3-Large, DenseNet121, and VGG16-small

Run `train_comparison.py` for training and `evaluate.py` for validation and testing. Each run writes to its own directory under `runs/`.

```powershell
foreach ($Model in @('resnet50', 'mobilenetv3', 'densenet121', 'vgg16_small')) {
    $Run = "comparison_${Model}_repro_seed0"
    & $Py train_comparison.py --model $Model --data $Data --name $Run `
      --epochs 80 --patience 20 --batch 16 --workers 4 --device 0 --seed 0
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $Run" }

    foreach ($Split in @('val', 'test')) {
        & $Py evaluate.py --model "runs/$Run/weights/best.pt" --data $Data --split $Split --device 0
    }
}
```

## Ablation experiments

### Vision and statistics branches

The first three configurations in Table 6 use five-class cross-entropy. The statistics branch computes cumulative area ratios at 15, 25, 35, 45, and 55 dBZ from the current frame.

| `--mode` | Configuration | Input |
| --- | --- | --- |
| `vgg` | Vision only | Three-frame radar tiles |
| `stats` | Statistical MLP only | Five current-frame cumulative area ratios |
| `fusion` | Vision-statistics fusion | Three-frame tiles and five cumulative area ratios |

```powershell
foreach ($Mode in @('vgg', 'stats', 'fusion')) {
    $Run = "area_${Mode}_repro_seed0"
    & $Py train_vgg_area_fusion.py --mode $Mode --data $Data --name $Run `
      --epochs 80 --patience 20 --batch 16 --workers 4 --device 0 --seed 0
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $Run" }

    & $Py train_vgg_area_fusion.py --evaluate "runs/$Run/weights/best.pt" `
      --data $Data --split test --batch 16 --workers 4 --device 0
}
```

Training writes validation metrics in `metrics_val.json` and per-sample predictions in `metrics_val.csv`. Independent evaluation writes the corresponding test files.

### AGS-VSFNet fine-tuning

The fourth configuration in Table 6 starts from the vision-statistics fusion checkpoint and adds asymmetric group supervision for 20 epochs. The group loss weight is 0.05. The miss and false alarm costs are 1.5 and 1.0, respectively.

```powershell
$Fusion = 'runs/area_fusion_repro_seed0/weights/best.pt'

& $Py train_area_warning_refine.py --checkpoint $Fusion --data $Data `
  --name area_refine_group_repro_seed0 --group-weight 0.05 --fn-cost 1.5 --fp-cost 1.0 `
  --epochs 20 --batch 16 --workers 4 --device 0 --seed 0
if ($LASTEXITCODE -ne 0) { throw 'AGS-VSFNet fine-tuning failed' }

& $Py train_area_warning_refine.py --evaluate runs/area_refine_group_repro_seed0/weights/best_accuracy.pt `
  --data $Data --split test --batch 16 --workers 4 --device 0
```

To fine-tune from the archived fusion checkpoint, set `$Fusion` to `runs/vgg16_area_fusion_seed0/weights/best.pt`. The fusion ablation results use the initial training protocol. AGS-VSFNet includes the additional fine-tuning stage.

## Run the web system

The historical query from Section 3.2.4 uses `system/model/best_accuracy.pt`, city boundaries in `system/data/cities.geojson`, the radar archive under `system/data/weather/`, and `system/data/weather_index.json`. If the deployment checkpoint is missing, copy it from `rainfall_classification/runs/area_refine_group_seed0/weights/best_accuracy.pt`.

### First-time setup

From the project root, install the backend dependencies in the Python environment and set up the frontend with Node.js 24 and pnpm 11.25.0. Set `$Py` to the interpreter path in your current PowerShell window.

```powershell
& $Py -m pip install -r system/backend/requirements.lock.txt
& $Py system/backend/manage.py migrate

# Install pnpm if it is missing.
npm install -g pnpm@11.25.0

Push-Location system/frontend
pnpm install --frozen-lockfile
Pop-Location
```

Start both services with the [quick-start commands](#web-system).

| Address | Purpose |
| --- | --- |
| [127.0.0.1:5173](http://127.0.0.1:5173/) | Web workbench |
| [127.0.0.1:8000/api/health/](http://127.0.0.1:8000/api/health/) | Django health check |
| [127.0.0.1:5173/api/health/](http://127.0.0.1:5173/api/health/) | API check through the frontend proxy |

### Historical query from the paper

Select Hefei and `2026-10-20 14:12` in Beijing time, then submit the query. The example uses the radar frames at `14:00`, `14:06`, and `14:12` and identifies light rain. The regional rainfall report includes the location, observation time, and scope. The system reports missing observations or insufficient valid echoes when the corresponding evidence is unavailable.

## Results

- Each run stores its metrics in `metrics_*.json` and per-sample predictions in the corresponding CSV. Evaluation reports accuracy, macro recall, macro F1, CSI, false alarm rate, and miss rate. The severe-rainfall group combines rainstorm and severe rainstorm.
- On the paper's test set, AGS-VSFNet achieved 94.98% accuracy, 95.02% macro recall, and 95.07% macro F1. The severe-rainfall CSI was 95.03%, the false alarm rate was 1.89%, and the miss rate was 3.20%. [AGS-VSFNet test results](runs/area_refine_group_seed0/metrics_best_accuracy_test.json)
