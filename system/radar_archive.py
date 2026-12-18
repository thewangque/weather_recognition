"""Indexed local radar archive and deterministic Chinese date/time extraction."""
from __future__ import annotations
import argparse
from bisect import bisect_left
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent
DEFAULT_ROOT = ROOT/'data'/'weather'
DEFAULT_INDEX = ROOT/'data'/'weather_index.json'
ZONE = ZoneInfo('Asia/Shanghai')
NAME = re.compile(r'^(\d{8})_(\d{6})\.png$', re.I)


def build_index(root=DEFAULT_ROOT, output=DEFAULT_INDEX):
    root, output = Path(root).resolve(), Path(output)
    if not root.is_dir():
        raise ValueError('The historical radar directory does not exist.')
    entries, seen = [], set()
    for path in root.rglob('*'):
        match = NAME.fullmatch(path.name)
        if not path.is_file() or not match:
            continue
        try:
            stamp = datetime.strptime(''.join(match.groups()), '%Y%m%d%H%M%S').isoformat()
        except ValueError:
            continue
        if stamp in seen:
            raise ValueError(f'Duplicate timestamp {stamp}. Separate the data sources before indexing.')
        seen.add(stamp)
        entries.append({'time': stamp, 'path': path.relative_to(root).as_posix()})
    entries.sort(key=lambda row: row['time'])
    days, hours = {}, {}
    for i, row in enumerate(entries):
        days.setdefault(row['time'][:10], []).append(i)
        hours.setdefault(row['time'][:13], i)
    value = dict(version=1, timezone='Asia/Shanghai', count=len(entries),
                 generated_at=datetime.now(ZONE).isoformat(), entries=entries, days=days, hours=hours)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(output)
    return value


def number(text):
    if text.isdigit():
        return int(text)
    text = text.replace('\u4e24', '\u4e8c')
    digits = '\u96f6\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d'
    if text in digits:
        return digits.index(text)
    if '\u5341' in text:
        a, b = text.split('\u5341')
        return (digits.index(a) if a else 1)*10 + (digits.index(b) if b else 0)
    raise ValueError('Unrecognized number in the time expression.')


def parse_time(text, now=None):
    """None means upload query; explicit but incomplete times require clarification."""
    now = now or datetime.now(ZONE)
    if now.tzinfo:
        now = now.astimezone(ZONE)
    text = re.sub(r'([\u70b9\u65f6])(\u4e00\u523b|\u4e09\u523b)', lambda m: m[1] + ('15\u5206' if m[2] == '\u4e00\u523b' else '45\u5206'), text)
    date_match = re.search(r'(?:(\d{4})[\u5e74/.-])?(\d{1,2})[\u6708/.-](\d{1,2})(?:\u65e5|\u53f7)?', text)
    compact = re.search(r'(?<!\d)(\d{4})(\d{2})(\d{2})[_\s](\d{2})(\d{2})(\d{2})(?!\d)', text)
    clock = re.search(r'([\u96f6\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\u4e24\d]{1,3})[\u70b9\u65f6:：](?:([\u96f6\u4e00\u4e8c\u4e09\u56db\u4e94\u516d\u4e03\u516b\u4e5d\u5341\d]{1,3})(?:\u5206)?|([\u534a\u6574]))?(?:[:：](\d{1,2}))?', text)
    relative = re.search(r'\u4eca\u5929|\u4eca\u65e5|\u6628\u5929|\u6628\u65e5|\u524d\u5929|\u660e\u5929|\u540e\u5929', text)
    if not any((date_match, compact, clock, relative)):
        return None
    if clock and len(list(clock.re.finditer(text))) > 1:
        raise ValueError('Multiple times were detected. Query one time at a time.')
    if date_match and len(list(date_match.re.finditer(text))) > 1:
        raise ValueError('Multiple dates were detected. Query one date at a time.')
    if (re.search(r'\u5230|\u81f3|\u4e4b\u95f4|\u65f6\u95f4\u6bb5', text) and (len(re.findall(r'[\u70b9\u65f6:：]', text)) > 1 or '\u65f6\u95f4\u6bb5' in text)) or re.search(r'\d{1,2}\s*(?:\u5230|\u81f3|[-~～—])\s*\d{1,2}[\u70b9\u65f6]', text):
        raise ValueError('Specify one observation time, for example 2026-10-20 14:12. Query time ranges one observation at a time.')
    if compact:
        year, month, day, hour, minute, second = map(int, compact.groups())
        precision = 'minute'
    else:
        if not date_match and not relative:
            raise ValueError('Specify the observation date, for example 2026-10-20.')
        if date_match:
            year, month, day = int(date_match[1] or now.year), int(date_match[2]), int(date_match[3])
        else:
            delta = {'\u4eca\u5929':0,'\u4eca\u65e5':0,'\u6628\u5929':-1,'\u6628\u65e5':-1,'\u524d\u5929':-2,'\u660e\u5929':1,'\u540e\u5929':2}[relative[0]]
            day_value = now + timedelta(days=delta)
            year, month, day = day_value.year, day_value.month, day_value.day
        if not clock:
            raise ValueError('Specify the observation hour, for example 14:00.')
        hour = number(clock[1])
        minute = number(clock[2]) if clock[2] else 30 if clock[3] == '\u534a' else 0
        second = int(clock[4] or 0)
        precision = 'minute' if clock[2] or clock[3] == '\u534a' else 'hour'
        if re.search(r'\u4e0b\u5348|\u665a\u4e0a|\u508d\u665a|\u4e2d\u5348', text) and 1 <= hour < 12:
            hour += 12
        if re.search(r'\u51cc\u6668|\u4e0a\u5348|\u65e9\u4e0a', text) and hour == 12:
            hour = 0
    try:
        requested = datetime(year, month, day, hour, minute, second)
    except ValueError as exc:
        raise ValueError('Invalid date or time. Check the year, month, day, hour, and minute.') from exc
    if requested > now.replace(tzinfo=None):
        raise ValueError('Only archived historical radar observations are available.')
    return {'requested_time': requested.isoformat(), 'precision': precision, 'timezone':'Asia/Shanghai'}


class RadarArchive:
    def __init__(self, root=DEFAULT_ROOT, index=DEFAULT_INDEX):
        self.root, self.index = Path(root).resolve(), Path(index)

    def catalog(self, day=None):
        """Expose actual frames for one Beijing calendar day, never padded to 24h."""
        if not self.index.exists():
            build_index(self.root,self.index)
        try:
            data=json.loads(self.index.read_text(encoding='utf-8'))
        except (OSError,ValueError) as exc:
            raise ValueError('The archive index is unavailable. Rebuild the index.') from exc
        days=[{'date':key,'count':len(indices)} for key,indices in sorted(data['days'].items())]
        playable=[row['date'] for row in days if row['count']>1]
        default=playable[-1] if playable else days[-1]['date'] if days else None
        selected=day or default
        if day:
            try:
                if datetime.strptime(day,'%Y-%m-%d').strftime('%Y-%m-%d')!=day:
                    raise ValueError
            except ValueError:
                raise ValueError('Use the YYYY-MM-DD date format.')
        if selected and selected not in data['days']:
            raise ValueError('No archived radar images for the selected date.')
        frames=[{'time':data['entries'][i]['time']} for i in data['days'].get(selected,[])]
        return {'days':days,'date':selected,'default_date':default,'timezone':'Asia/Shanghai',
                'region':'China','source':'Local radar archive','frames':frames}

    def frame(self, stamp):
        """Resolve only a timestamp already present in the server-owned index."""
        if not isinstance(stamp,str) or len(stamp)!=19:
            raise ValueError('Select a valid radar observation time.')
        try:
            datetime.strptime(stamp,'%Y-%m-%dT%H:%M:%S')
        except ValueError as exc:
            raise ValueError('Invalid radar observation time.') from exc
        if not self.index.exists():
            build_index(self.root,self.index)
        data=json.loads(self.index.read_text(encoding='utf-8'))
        row=next((r for r in data['entries'] if r['time']==stamp),None)
        if row is None:
            raise ValueError('No radar image is archived at the selected time.')
        path=(self.root/row['path']).resolve()
        if self.root not in path.parents or not path.is_file():
            raise ValueError('Archive image unavailable. Rebuild the index.')
        return path

    def select(self, query):
        if not self.index.exists():
            build_index(self.root, self.index)
        data = json.loads(self.index.read_text(encoding='utf-8'))
        entries = data['entries']
        requested = query['requested_time']
        indices = data['days'].get(requested[:10], [])
        if not indices:
            raise ValueError('No archived radar images for the selected date. Select a date with observations.')
        if query['precision'] == 'hour':
            target = data['hours'].get(requested[:13])
            if target is None:
                raise ValueError('No radar images in the selected hour. Select an hour with observations.')
        else:
            times = [entries[i]['time'] for i in indices]
            position = bisect_left(times, requested)
            candidates = indices[max(0, position-1):position+1]
            value = datetime.fromisoformat(requested)
            target = min(candidates, key=lambda i: (abs((datetime.fromisoformat(entries[i]['time'])-value).total_seconds()), entries[i]['time']))
        if target < 2:
            raise ValueError('Two previous radar images are required to construct a three-frame input.')
        frames = entries[target-2:target+1]
        previous_day = (datetime.fromisoformat(entries[target]['time'])-timedelta(days=1)).date().isoformat()
        if any(row['time'][:10] not in (previous_day, entries[target]['time'][:10]) for row in frames):
            raise ValueError('A missing day prevents construction of a continuous three-frame input.')
        paths = []
        for row in frames:
            path = (self.root/row['path']).resolve()
            if self.root not in path.parents or not path.is_file():
                raise ValueError('An indexed radar image is unavailable. Rebuild the index.')
            paths.append(path)
        stamps = [row['time'] for row in frames]
        gaps = [(datetime.fromisoformat(b)-datetime.fromisoformat(a)).total_seconds() for a,b in zip(stamps, stamps[1:])]
        return paths, dict(**query, matched_time=stamps[-1], frame_times=stamps,
                          frame_interval_seconds=gaps, selection_rule='nearest' if query['precision']=='minute' else 'first_in_hour')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the local radar archive index')
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--output', type=Path, default=DEFAULT_INDEX)
    args = parser.parse_args()
    value = build_index(args.root, args.output)
    print(f"Indexed {value['count']} images across {len(value['days'])} days -> {args.output}")
