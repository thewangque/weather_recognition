"""Download and cache DataV administrative boundaries; reruns reuse local files."""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent / 'data' / 'boundaries'
BASE = 'https://geo.datav.aliyun.com/areas_v3/bound/'


def fetch(filename):
    path = ROOT / filename
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    response = requests.get(BASE + filename, timeout=60)
    response.raise_for_status()
    data = response.json()
    if data.get('type') != 'FeatureCollection' or not data.get('features'):
        raise ValueError(f'Invalid boundary response: {filename}')
    path.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    return data


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    country = fetch('100000_full.json')
    # Municipalities, Hong Kong, Macao and Taiwan stay whole at this level.
    whole = {110000, 120000, 310000, 500000, 710000, 810000, 820000}
    provinces = [f for f in country['features']
                 if str(f['properties'].get('adcode', '')).isdigit()]
    targets = [f"{f['properties']['adcode']}_full.json" for f in provinces
               if int(f['properties']['adcode']) not in whole]
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, targets))
    features = []
    for province in provinces:
        code = int(province['properties']['adcode'])
        children = [province] if code in whole else fetch(f'{code}_full.json')['features']
        for child in children:
            child['properties']['province_name'] = province['properties']['name']
            child['properties']['province_adcode'] = code
            features.append(child)
    out = ROOT.parent / 'cities.geojson'
    out.write_text(json.dumps({'type':'FeatureCollection','features':features}, ensure_ascii=False), encoding='utf-8')
    print(f'Saved {len(features)} regions to {out}')


if __name__ == '__main__':
    main()
