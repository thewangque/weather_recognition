"""Administrative region masks for the supplied national radar image template."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

if __package__:
    from .output_paths import project_path
else:
    from output_paths import project_path

ROOT = Path(__file__).resolve().parent


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


class RadarPartitioner:
    """Reusable, offline partition service. Coordinates use original-image pixels."""

    def __init__(self, calibration=ROOT / 'map_calibration.json',
                 boundaries=ROOT / 'data/cities.geojson'):
        self.config = read_json(calibration)
        self.features = read_json(boundaries)['features']
        points = self.config['control_points']
        lonlat = np.array([[p['lon'], p['lat']] for p in points])
        target = np.array([p['pixel'] for p in points])
        # Fit a spherical Lambert conic family plus an affine pixel transform.
        def fit(n):
            basis = self.basis(lonlat, n)
            matrix = np.linalg.lstsq(basis, target, rcond=None)[0]
            residuals = np.linalg.norm(basis @ matrix - target, axis=1)
            return float(np.mean(residuals ** 2)), matrix, residuals
        lo, hi = .1, .95
        for _ in range(5):
            candidates = np.linspace(lo, hi, 101)
            self.n = min(candidates, key=lambda n: fit(n)[0])
            step = (hi - lo) / 100
            lo, hi = self.n - step, self.n + step
        mse, self.matrix, residuals = fit(self.n)
        self.registration = {
            'method': 'approximate spherical conic + affine, manual control points',
            'rmse_pixels': mse ** .5, 'max_residual_pixels': float(max(residuals)),
            'conic_n': float(self.n), 'matrix': self.matrix.tolist(),
            'control_residuals': [dict(name=p['name'], pixels=float(e))
                                  for p, e in zip(points, residuals)],
            'limitation': 'Control-point residuals are not independent boundary accuracy. '
                          'Source projection and boundary datum have not been verified.'}

    @staticmethod
    def basis(lonlat, n):
        lon, lat = np.radians(np.asarray(lonlat)[:, :2]).T
        rho = np.tan(np.pi / 4 + lat / 2) ** (-n)
        theta = n * (lon - np.radians(105))
        return np.column_stack((rho * np.sin(theta), -rho * np.cos(theta), np.ones(len(lon))))

    def project(self, coordinates):
        return self.basis(coordinates, self.n) @ self.matrix

    def select(self, query=None):
        if query is None:
            return self.features
        exact = [f for f in self.features if str(f['properties']['adcode']) == query
                 or f['properties']['name'] == query]
        matches = exact or [f for f in self.features if query in f['properties']['name']]
        if len(matches) != 1:
            raise ValueError(f'Region must match exactly one entry: {query}; '
                             f"candidates: {[f['properties']['name'] for f in matches]}")
        return matches

    def mask(self, feature):
        size = tuple(self.config['template_size'])
        mask = Image.new('L', size)
        geom = feature['geometry']
        if geom['type'] not in ('Polygon', 'MultiPolygon'):
            raise ValueError(f"Unsupported geometry: {geom['type']}")
        polygons = [geom['coordinates']] if geom['type'] == 'Polygon' else geom['coordinates']
        for polygon in polygons:
            # Separate layers prevent one polygon's hole erasing another island.
            layer = Image.new('L', size)
            draw = ImageDraw.Draw(layer)
            for i, ring in enumerate(polygon):
                xy = self.project(ring)
                draw.polygon([tuple(p) for p in xy], fill=255 if i == 0 else 0)
            mask = Image.fromarray(np.maximum(np.asarray(mask), np.asarray(layer)))
        valid = Image.new('L', size)
        x0, y0, x1, y1 = self.config['map_bbox']
        ImageDraw.Draw(valid).rectangle((x0, y0, x1 - 1, y1 - 1), fill=255)
        for x0, y0, x1, y1 in self.config['excluded_boxes']:
            ImageDraw.Draw(valid).rectangle((x0, y0, x1 - 1, y1 - 1), fill=0)
        return Image.fromarray(np.minimum(np.asarray(mask), np.asarray(valid)))

    def extract(self, image, query):
        """Return full-size RGB image and a separate valid-region mask."""
        if image.size != tuple(self.config['template_size']):
            raise ValueError('Image dimensions differ from the calibrated template; recalibrate first.')
        feature = self.select(query)[0]
        mask = self.mask(feature)
        return Image.composite(image.convert('RGB'), Image.new('RGB', image.size), mask), mask


def run(input_path, output, query=None, calibration=ROOT / 'map_calibration.json'):
    service = RadarPartitioner(calibration)
    output = Path(output)
    image = Image.open(input_path).convert('RGB')
    if image.size != tuple(service.config['template_size']):
        raise ValueError('Uncalibrated image dimensions. Do not resize arbitrary maps to this template.')
    output.mkdir(parents=True, exist_ok=True)
    overlay = image.convert('RGBA')
    records, cards = [], []
    try:
        font = ImageFont.truetype("msyh.ttc", 16)
    except OSError:
        font = ImageFont.load_default()
    for feature in service.select(query):
        props = feature['properties']
        code, name = str(props['adcode']), props['name']
        mask = service.mask(feature)
        bbox = mask.getbbox()
        record = dict(adcode=code, name=name, province=props['province_name'],
                      bbox=bbox, valid_pixels=int(np.count_nonzero(np.asarray(mask))))
        records.append(record)
        if bbox is None:
            record['status'] = 'outside_main_map'
            continue
        directory = output / 'cities' / f'{code}_{name}'
        directory.mkdir(parents=True, exist_ok=True)
        mask.save(directory / 'mask.png')
        masked = Image.composite(image, Image.new('RGB', image.size), mask)
        masked.save(directory / 'masked.png')
        rgba = image.convert('RGBA')
        rgba.putalpha(mask)
        crop = rgba.crop(bbox)
        crop.save(directory / 'crop.png')
        record.update(status='ok', directory=directory.relative_to(output).as_posix())
        tint = Image.new('RGBA', image.size, (*hashlib.sha256(code.encode()).digest()[:3], 0))
        tint.putalpha(mask.point(lambda v: 55 if v else 0))
        overlay = Image.alpha_composite(overlay, tint)
        a = np.asarray(mask) > 0
        interior = np.zeros_like(a)
        interior[1:-1, 1:-1] = a[1:-1, 1:-1] & a[:-2, 1:-1] & a[2:, 1:-1] & a[1:-1, :-2] & a[1:-1, 2:]
        edge = Image.fromarray(((a & ~interior) * 180).astype('uint8'))
        overlay.paste((45, 35, 70, 255), (0, 0), edge)
        card = Image.new('RGB', (192, 172), '#eeeeee')
        thumb = crop.copy()
        thumb.thumbnail((184, 140))
        card.paste(thumb, ((192 - thumb.width)//2, 4 + (140-thumb.height)//2), thumb)
        ImageDraw.Draw(card).text((5, 147), f'{code} {name}', font=font, fill='black')
        cards.append(card)
    overlay.convert('RGB').save(output / 'overview.png')
    for start in range(0, len(cards), 60):
        page = cards[start:start+60]
        sheet = Image.new('RGB', (192*6, 172*((len(page)+5)//6)), 'white')
        for i, card in enumerate(page):
            sheet.paste(card, ((i%6)*192, (i//6)*172))
        sheet.save(output / f'contact_sheet_{start//60+1:02d}.jpg')
    manifest = dict(source=project_path(input_path), image_size=image.size,
                    boundary_source='https://geo.datav.aliyun.com/areas_v3/bound/',
                    calibration=service.registration, regions=records,
                    region_count=len(records), successful_count=sum(r['status']=='ok' for r in records))
    (output / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(regions=len(records), exported=manifest['successful_count'],
                          registration=service.registration, output=str(output.resolve())), ensure_ascii=True, indent=2))
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'test')
    parser.add_argument('--city', help='Exact administrative code or unambiguous city name')
    parser.add_argument('--calibration', type=Path, default=ROOT / 'map_calibration.json')
    args = parser.parse_args()
    images = sorted(ROOT.glob('*.png'))
    default = [p for p in images if p.name.startswith('z_rada_')]
    if args.input is None and len(default) != 1:
        parser.error('Specify --input when there is not exactly one z_rada_ PNG.')
    run(args.input or default[0], args.output, args.city, args.calibration)
