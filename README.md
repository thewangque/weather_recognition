# Radar-Based Rainfall Recognition

This project turns composite weather radar images into rainfall intensity classifications and regional rainfall reports. It includes tools for preparing three-frame radar tiles, training and evaluating classifiers, and running a Django and Vue web interface for city-level recognition.

![Overall workflow for radar-based rainfall recognition and analysis](docs/radar-rainfall-framework.png)

AGS-VSFNet combines VGG16 features from three consecutive radar frames with five statistics from the current frame. Each statistic measures the fraction of the tile at or above a reflectivity threshold of 15, 25, 35, 45, or 55 dBZ. The classifier predicts light rain, moderate rain, heavy rain, rainstorm, or severe rainstorm. An asymmetric group loss gives misses in the rainstorm and severe rainstorm group a higher cost during fine-tuning. The web system uses the classification and radar evidence to generate reports for a selected city.

[Repository structure](#repository-structure) · [Environment setup](#environment-setup) · [Radar preprocessing](#radar-preprocessing) · [Rainfall classification](#rainfall-classification) · [Web system](#web-system)

## Repository structure

```text
weather_recognition/
├── docs/                                 -> Overall workflow figure used in this README
├── sample/                               -> Source radar PNGs for the preprocessing demo
├── util/                                 -> Radar color palette utilities
├── processed_rainfall_dataset_demo/       -> Example output from the demo preprocessing script
├── processed_rainfall_dataset_temporal3/  -> Three-frame dataset used by the training scripts
├── rainfall_classification/             -> Model training, evaluation, weights, and experiment outputs
├── system/                              -> City-level recognition, reporting, and the web application
├── preprocess_radar_dataset.py           -> Builds a small three-frame dataset from radar PNGs
└── requirements.txt                     -> Pinned Python dependencies for training and the web backend
```

## Environment setup

Use PowerShell from the `weather_recognition` directory. The Python requirements pin the CUDA 12.8 builds of PyTorch, Torchvision, and Torchaudio, so the installation command includes the PyTorch wheel index.

```powershell
conda create -n radar_yolo26 python=3.9 -y
conda activate radar_yolo26
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 -r requirements.txt
```

Activate `radar_yolo26` again in each new terminal that runs Python commands. The frontend requires Node.js 24 and pnpm 11.25.0.

## Portable paths

Keep the repository layout when moving the project. Prediction CSVs, experiment reports, training YAML files and recognition results use forward slashes relative to the repository root. Run commands that consume those files from the repository root. Command-line arguments such as --data are still relative to the current working directory. Files on a different drive require a separate location when moving the project.

In temporal_triplets.csv, split source_paths on the pipe character and resolve each frame under the original input archive. Resolve output_path under the dataset directory containing the CSV. The historical radar_sequences_2024_09 archive is separate from the processed tiles and is only needed to trace original frames.

## Radar preprocessing

From the repository root, run the following command to build a demonstration dataset from `sample/`.

```powershell
python preprocess_radar_dataset.py --input sample --output processed_rainfall_dataset_example
```

Use a new or empty output directory. The script converts radar colors to reflectivity, crops spatially aligned 40 × 40 tiles from three consecutive frames, and writes class folders under `train/`, `val/`, and `test/`. The RGB channels encode the two preceding frames and the current frame, in that order. The output also includes `temporal_triplets.csv` for tracing tiles to their source frames. The training commands below default to `processed_rainfall_dataset_temporal3/`.

## Rainfall classification

```text
rainfall_classification/
├── train.py                      -> Trains the YOLO26m classification baseline
├── train_comparison.py           -> Trains the ResNet50, MobileNetV3-Large, DenseNet121, and VGG16-small baselines
├── comparison_models.py          -> Model definitions for the comparison baselines
├── train_vgg_area_fusion.py      -> Trains the visual, statistics, and fusion configurations
├── train_area_warning_refine.py  -> Fine-tunes AGS-VSFNet with asymmetric group supervision
├── vgg_area_fusion.py            -> Defines the visual and statistical branches and their fusion
├── evaluate.py                   -> Evaluates baseline checkpoints on the validation or test split
├── diagnostics/                  -> Experiment analysis and diagnostic scripts
├── weights/                      -> Initialization checkpoints and cached pretrained weights
└── runs/                         -> Checkpoints, metrics, and other experiment outputs
```

### Train the comparison models

From the repository root, enter `rainfall_classification/` and run the command for the desired model.

```powershell
cd rainfall_classification
python train.py --name yolo26m_trial
python train_comparison.py --model resnet50 --name resnet50_trial
python train_comparison.py --model mobilenetv3 --name mobilenetv3_trial
python train_comparison.py --model densenet121 --name densenet121_trial
python train_comparison.py --model vgg16_small --name vgg16_small_trial
```

Use a fresh `--name` for each run. Pass `--data <path>` to select another dataset, or `--device cpu` to run without a CUDA GPU. YOLO26m uses `weights/yolo26m-cls.pt` for initialization.

### Train AGS-VSFNet

From `rainfall_classification/`, train the fusion model first, then fine-tune its best checkpoint with asymmetric group supervision.

```powershell
python train_vgg_area_fusion.py --mode fusion --name area_fusion_trial
python train_area_warning_refine.py --checkpoint runs/area_fusion_trial/weights/best.pt --name ags_vsfnet_trial
```

See the [classification guide](rainfall_classification/README.md) for reproduction settings, ablation experiments, and evaluation commands.

## Web system

```text
system/
├── backend/                       -> Django application
│   ├── manage.py                  -> Django management and development server commands
│   ├── config/                    -> Project settings and root URL configuration
│   └── api/                       -> Radar, recognition, weather, and reporting endpoints
├── frontend/                      -> Vue application served by Vite
│   ├── src/                       -> Views, components, and the API client
│   ├── package.json               -> Frontend dependencies and scripts
│   └── vite.config.js             -> Development server and Django API proxy
├── data/                          -> City boundaries, archived radar frames, and archive index
├── model/                         -> Deployment checkpoint and model metadata
├── prompts/                       -> Templates for language-model-assisted reports
├── radar_archive.py               -> Looks up historical radar observations
├── radar_feature_preprocessing.py -> Converts radar imagery to reflectivity features
├── rainfall_recognition.py        -> Runs city-level rainfall inference
├── rainfall_report.py             -> Builds regional rainfall reports
├── rainfall_config.json           -> Selects the deployed model and recognition settings
└── map_calibration.json           -> Aligns geographic boundaries with radar images
```

### Start the backend

In a terminal at the repository root, activate the Python environment, apply the database migrations, and start Django.

```powershell
conda activate radar_yolo26
cd system/backend
python manage.py migrate
python manage.py runserver
```

Verify that the [backend health endpoint](http://127.0.0.1:8000/api/health/) responds. Recognition uses `system/model/best_accuracy.pt` and `system/data/cities.geojson`. Historical queries also use `system/data/weather_index.json` and `system/data/weather/`.

### Start the frontend

Open a second terminal at the repository root. If pnpm is missing, install it with `npm install -g pnpm@11.25.0`. Install the frontend dependencies on the first run and start Vite.

```powershell
cd system/frontend
pnpm install --frozen-lockfile
npm run dev
```

Open the [web interface](http://127.0.0.1:5173/). Vite forwards `/api/` requests to Django at `127.0.0.1:8000`. With the radar archive available, select Hefei and `2026-10-20 14:12` Beijing time to try a historical query. See the [system guide](system/README.md) for radar input formats and report configuration.

## License

The original source code developed for this project is licensed
under the GNU General Public License v3.0 (GPL-3.0).

See the [LICENSE](LICENSE) file for details.

Third-party software, pretrained models, and datasets are
subject to their respective licenses and terms of use.
