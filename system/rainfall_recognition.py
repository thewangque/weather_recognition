"""Single-frame radar -> city mask -> reflectivity tiles -> trained classifier."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import uuid

import numpy as np
from PIL import Image

if __package__:
    from .output_paths import project_path
else:
    from output_paths import project_path

try:
    from .region_partition import ROOT, RadarPartitioner, read_json
    from .radar_feature_preprocessing import colors_to_dbz, dbz_to_gray
except ImportError:
    from region_partition import ROOT, RadarPartitioner, read_json
    from radar_feature_preprocessing import colors_to_dbz, dbz_to_gray

CLASSES = ('Xiaoyu', 'Zhongyu', 'Dayu', 'Baoyu', 'Dabaoyu')
CHINESE = dict(zip(CLASSES, ('\u5c0f\u96e8', '\u4e2d\u96e8', '\u5927\u96e8', '\u66b4\u96e8', '\u5927\u66b4\u96e8')))
GRAY_THRESHOLDS = (52, 86, 119, 153, 187)


def model_area_features(rgb):
    """Training-compatible five raw ratios, computed before the 224px transform."""
    if rgb.shape != (40, 40, 3) or rgb.dtype != np.uint8:
        raise ValueError('MLP features require an original 40x40 RGB uint8 tile.')
    return np.array([(rgb[:, :, 2] >= t).mean() for t in GRAY_THRESHOLDS], dtype='float32')


@dataclass
class PreparedRadar:
    source: str
    rgb: np.ndarray
    dbz: np.ndarray
    valid_color: np.ndarray


def quantify_city(dbz, valid_color, city_mask, threshold=15.0):
    """Area denominator is city pixels, including city pixels without echoes."""
    count = int(city_mask.sum())
    if not count:
        raise ValueError('The selected city has no valid pixels on the main map.')
    echo = city_mask & valid_color & (dbz >= threshold)
    values = dbz[echo]
    result = dict(city_pixels=count, echo_pixels=int(echo.sum()),
                  echo_ratio=float(echo.sum() / count),
                  mean_dbz=float(values.mean()) if values.size else None,
                  max_dbz=float(values.max()) if values.size else None,
                  cumulative_area_ratios={str(t): float(np.count_nonzero(
                      city_mask & valid_color & (dbz >= t)) / count) for t in (15,25,35,45,55)})
    return result, echo


def build_tiles(dbz, valid_color, city_mask, config, history=None):
    """Training grid: origin (0,0), 40px windows, 20px stride, 960×760 extent."""
    if not city_mask.any():
        raise ValueError('The selected city is outside the main map.')
    size = config['tile_size']
    stride = config['stride']
    height = min(dbz.shape[0], config['crop_height'])
    width = min(dbz.shape[1], config['crop_width'])
    records, images = [], []
    for top in range(0, height-size+1, stride):
        for left in range(0, width-size+1, stride):
            bottom, right = top+size, left+size
            sl = np.s_[top:bottom, left:right]
            local_mask = city_mask[sl]
            if not local_mask.any():
                continue
            stats, echo = quantify_city(dbz[sl], valid_color[sl], local_mask,
                                       config['mask_threshold_dbz'])
            gray = dbz_to_gray(dbz[sl], config['paper_max_dbz'])
            gray = np.where(echo, gray, 0).astype('uint8')
            if history is None:
                rgb = np.repeat(gray[..., None], 3, axis=2)
            else:
                channels = []
                for frame in history:
                    frame_echo = local_mask & frame.valid_color[sl] & (frame.dbz[sl] >= config['mask_threshold_dbz'])
                    frame_gray = dbz_to_gray(frame.dbz[sl], config['paper_max_dbz'])
                    channels.append(np.where(frame_echo, frame_gray, 0).astype('uint8'))
                rgb = np.stack(channels + [gray], axis=2)
            coverage = stats['city_pixels']/(size*size)
            status = ('insufficient_city_pixels' if stats['city_pixels'] < config['min_city_pixels']
                      else 'low_city_coverage' if coverage < config['min_city_coverage']
                      else 'no_valid_echo' if not stats['echo_pixels']
                      else 'below_echo_threshold' if stats['echo_ratio'] < config['min_echo_ratio']
                      else 'ready')
            records.append(dict(index=len(records), bbox=[left,top,right,bottom],
                                row=top//stride, col=left//stride,
                                city_coverage=coverage, status=status,
                                mlp_features=model_area_features(rgb).tolist(),
                                mlp_feature_denominator=size*size, **stats))
            images.append(rgb)
    return records, images


def aggregate_overlapping_tiles(records, probabilities, city_mask):
    """Average each covered city's pixel once, even where grid windows overlap."""
    if len(records) != len(probabilities):
        raise ValueError('The tile and probability counts differ.')
    counts = np.zeros(city_mask.shape, dtype='uint16')
    for record in records:
        left, top, right, bottom = record['bbox']
        counts[top:bottom, left:right] += city_mask[top:bottom, left:right]
    weights = []
    for record in records:
        left, top, right, bottom = record['bbox']
        local = counts[top:bottom, left:right]
        effective_area = np.divide(1., local, out=np.zeros(local.shape), where=local>0).sum()
        weights.append(float(effective_area))
    covered = int(np.count_nonzero(counts))
    if not covered:
        return None, 0, weights
    return np.average(probabilities, axis=0, weights=weights), covered, weights


class FusionClassifier:
    """Load system/model grouped-refinement VGG + cumulative-area MLP once."""

    def __init__(self, checkpoint, device=None):
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError('Use the Python environment with PyTorch and torchvision installed.') from exc
        try:
            from .model.vgg_area_fusion import AreaFusionModel, area_statistics, CLASSES as MODEL_CLASSES
        except ImportError:
            from model.vgg_area_fusion import AreaFusionModel, area_statistics, CLASSES as MODEL_CLASSES
        from ultralytics.data.augment import classify_transforms
        self.torch = torch
        torch.set_num_threads(min(4, torch.get_num_threads()))
        self.device = torch.device(device or ('cuda:0' if torch.cuda.is_available() else 'cpu'))
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Model checkpoint not found: {checkpoint}')
        ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
        if (ck.get('format') != 'area_warning_refine_v1' or ck.get('mode') != 'fusion'
                or tuple(ck.get('thresholds', ())) != GRAY_THRESHOLDS):
            raise ValueError('Use the grouped VGG + MLP checkpoint with matching gray thresholds.')
        if tuple(MODEL_CLASSES) != CLASSES:
            raise ValueError('The fusion model class order differs from the recognition class order.')
        self.model = AreaFusionModel('fusion', pretrained=False)
        self.model.load_state_dict(ck['state_dict'], strict=True)
        self.model = self.model.float().to(self.device).eval()
        self.area_statistics = area_statistics
        self.transform = classify_transforms(size=224)
        self.epoch = ck.get('epoch')
        self.checkpoint = project_path(checkpoint)

    def predict(self, images, batch_size=16):
        if batch_size < 1:
            raise ValueError('batch_size must be positive.')
        probabilities = []
        with self.torch.inference_mode():
            for start in range(0, len(images), batch_size):
                originals = images[start:start+batch_size]
                batch = self.torch.stack([self.transform(Image.fromarray(rgb))
                                         for rgb in originals]).to(self.device)
                # Reuse the original model's feature function, with full-tile denominator.
                stats = self.torch.from_numpy(np.stack([self.area_statistics(rgb)
                                                       for rgb in originals])).to(self.device)
                probs = self.model(batch, stats).softmax(dim=1)
                probabilities.extend(probs.detach().cpu().numpy())
        return np.asarray(probabilities, dtype='float32').reshape(-1,len(CLASSES))


class RainfallRecognitionService:
    """Initialize at backend startup; prepare an upload once; query multiple cities."""

    def __init__(self, config_path=ROOT/'rainfall_config.json', device=None):
        config_path = Path(config_path).resolve()
        self.config = read_json(config_path)
        c = self.config
        if c['tile_size'] != 40 or c['paper_max_dbz'] != 75:
            raise ValueError('The model requires 40-pixel tiles and 0-75 dBZ grayscale coding.')
        if c['min_city_pixels'] < 1 or not 0 <= c['min_echo_ratio'] <= 1:
            raise ValueError('Invalid minimum city pixel count or echo ratio.')
        self.partitioner = RadarPartitioner()
        if c['stride'] != 20 or (c['crop_width'],c['crop_height']) != (960,760):
            raise ValueError('The model requires a 960x760 grid, 40-pixel tiles, and stride 20.')
        if not 0 <= c['min_city_coverage'] <= 1:
            raise ValueError('City coverage must be between 0 and 1.')
        self.classifier = FusionClassifier(config_path.parent / c['checkpoint'], device)

    def prepare_image(self, image_path):
        with Image.open(image_path) as source:
            image = source.convert('RGB')
        if image.size != tuple(self.partitioner.config['template_size']):
            raise ValueError('The image does not match the 960x859 registration template.')
        rgb = np.array(image)
        palette = np.array(self.config['palette'], dtype='float32')
        dbz, valid = colors_to_dbz(rgb, palette[:,0], palette[:,1:], 'rgb',
                                   self.config['color_distance_threshold'])
        return PreparedRadar(project_path(image_path), rgb, dbz, valid)

    def recognize(self, prepared, city, output=ROOT/'test'/'recognition', history=None):
        if history is not None and (len(history) != 2 or any(frame.dbz.shape != prepared.dbz.shape for frame in history)):
            raise ValueError('Provide two preceding frames using the same template in chronological order.')
        feature = self.partitioner.select(city)[0]
        props = feature['properties']
        mask_image = self.partitioner.mask(feature)
        mask = np.asarray(mask_image) > 0
        summary, echo = quantify_city(prepared.dbz, prepared.valid_color, mask,
                                     self.config['mask_threshold_dbz'])
        records, images = build_tiles(prepared.dbz, prepared.valid_color, mask, self.config, history)
        ready = [i for i, r in enumerate(records) if r['status'] == 'ready']
        probabilities = self.classifier.predict([images[i] for i in ready])
        for index, probs in zip(ready, probabilities):
            choice = int(probs.argmax())
            records[index].update(status='classified', rainfall_class=CHINESE[CLASSES[choice]],
                                  confidence=float(probs[choice]),
                                  probabilities={CHINESE[n]:float(p) for n,p in zip(CLASSES,probs)})
        prediction, confidence, scores = None, None, None
        classified_pixels = 0
        if ready:
            aggregate, classified_pixels, weights = aggregate_overlapping_tiles(
                [records[i] for i in ready], probabilities, mask)
            for index, weight in zip(ready, weights):
                records[index]['aggregation_weight_pixels'] = weight
            choice = int(aggregate.argmax())
            prediction, confidence = CHINESE[CLASSES[choice]], float(aggregate[choice])
            scores = {CHINESE[n]:float(p) for n,p in zip(CLASSES,aggregate)}
            status = 'classified'
        else:
            status = ('insufficient_city_pixels' if summary['city_pixels'] < self.config['min_city_pixels']
                      else 'outside_training_grid' if not records
                      else 'no_valid_echo' if not summary['echo_pixels']
                      else 'insufficient_coverage' if all(r['status'] in ('low_city_coverage','insufficient_city_pixels') for r in records)
                      else 'insufficient_echo')
            if status == 'no_valid_echo':
                status = 'no_rain_detected'
                prediction = '\u6682\u65f6\u6ca1\u6709\u964d\u96e8'
        bbox = mask_image.getbbox()
        directory = Path(output) / f"{props['adcode']}_{props['name']}" / uuid.uuid4().hex[:12]
        (directory/'tiles').mkdir(parents=True, exist_ok=False)
        masked = np.where(mask[...,None], prepared.rgb, 0).astype('uint8')
        Image.fromarray(masked).crop(bbox).save(directory/'city_only.png')
        mask_image.crop(bbox).save(directory/'city_mask.png')
        if history is not None:
            for index, frame in enumerate([*history, prepared]):
                city_rgb = np.where(mask[..., None], frame.rgb, 0).astype('uint8')
                Image.fromarray(city_rgb).crop(bbox).save(directory/f'frame_{index}.png')
        gray = np.where(echo, dbz_to_gray(prepared.dbz,self.config['paper_max_dbz']),0).astype('uint8')
        Image.fromarray(gray).crop(bbox).save(directory/'reflectivity_gray.png')
        np.savez_compressed(directory/'reflectivity.npz',
                            dbz=np.where(mask,prepared.dbz,np.nan), city_mask=mask,
                            valid_color=prepared.valid_color & mask, echo_mask=echo)
        for record, image in zip(records,images):
            Image.fromarray(image).save(directory/'tiles'/f"{record['index']:04d}.png")
            left, top, right, bottom = record['bbox']
            mask_image.crop((left,top,right,bottom)).save(directory/'tiles'/f"{record['index']:04d}_mask.png")
        grid_mask = np.zeros_like(mask)
        for record in records:
            left, top, right, bottom = record['bbox']
            grid_mask[top:bottom,left:right] |= mask[top:bottom,left:right]
        result = dict(status=status, city=props['name'], adcode=props['adcode'],
                      rainfall_class=prediction, confidence=confidence, class_probabilities=scores,
                      statistics=summary, tiles=records, classified_tiles=len(ready),
                      classified_city_pixels=classified_pixels,
                      classified_city_fraction=classified_pixels/summary['city_pixels'],
                      training_grid_city_fraction=float(grid_mask.sum()/summary['city_pixels']),
                      aggregation='mean probabilities per city pixel, then area mean; overlapping pixels counted once',
                      model_type=self.config['model_type'], model_epoch=self.classifier.epoch,
                      observation_record=dict(image_size=[prepared.rgb.shape[1],prepared.rgb.shape[0]],
                          city_bbox=list(bbox),grid_extent=[0,0,self.config['crop_width'],self.config['crop_height']],
                          tile_size=self.config['tile_size'],stride=self.config['stride'],
                          tile_row_range=[min(r['row'] for r in records),max(r['row'] for r in records)] if records else None,
                          tile_col_range=[min(r['col'] for r in records),max(r['col'] for r in records)] if records else None,
                          sample_tile_positions=[dict(row=r['row'],col=r['col'],bbox=r['bbox'],status=r['status']) for r in records[:5]]),
                      classification_source='no_echo_rule' if status=='no_rain_detected' else 'fusion_model' if status=='classified' else None,
                      input_mode='temporal_three_frames' if history is not None else 'single_image_repeated_channels; not real temporal frames',
                      frame_sources=[frame.source for frame in [*history, prepared]] if history is not None else [prepared.source],
                      mlp_gray_thresholds=list(GRAY_THRESHOLDS),
                      source=prepared.source, checkpoint=self.classifier.checkpoint,
                      output=project_path(directory), preprocessing=self.config,
                      limitations=['Approximate template georeferencing; administrative edge errors possible.',
                                   'Single-image palette conversion and city-masked inputs differ from training data.',
                                   *(['Single current frame is repeated into three channels; no historical information.'] if history is None else []),
                                   'MLP uses full 1600px denominator; city reporting uses city-only denominator.',
                                   'City-mask zeros can still affect the CNN and dilute MLP area ratios.',
                                   'Softmax confidence is not calibrated accuracy; no_rain_detected is a separate threshold rule, not a learned sixth class.',
                                   'Class describes eligible rainy tiles, not every pixel in the city.'])
        (directory/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return result
