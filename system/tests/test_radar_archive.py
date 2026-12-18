import json
from datetime import datetime
from pathlib import Path
import tempfile
import unittest
from system.radar_archive import build_index, RadarArchive, parse_time, ZONE

NOW = datetime(2026,10,21,18,tzinfo=ZONE)

class ArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]/'test', prefix='archive-')
        self.root = Path(self.temp.name)
        self.index = self.root/'index.json'
        for stamp in ['20261019_234800','20261019_235400','20261020_000000','20261020_000600',
                      '20261020_140600','20261020_141200','20261020_141800']:
            path = self.root/stamp[:8]/f'{stamp}.png'
            path.parent.mkdir(exist_ok=True)
            path.touch()
        build_index(self.root, self.index)
        self.archive = RadarArchive(self.root, self.index)

    def tearDown(self):
        self.temp.cleanup()

    def select(self, text):
        return self.archive.select(parse_time(text,NOW))

    def test_minute_nearest_and_tie_prefers_earlier(self):
        _, result = self.select('2026\u5e7410\u670820\u65e514\u70b914\u5206\u5408\u80a5\u96e8\u5927\u5417')
        self.assertEqual(result['matched_time'],'2026-10-20T14:12:00')
        _, result = self.select('2026-10-20 14:15 \u5357\u4eac\u964d\u96e8')
        self.assertEqual(result['matched_time'],'2026-10-20T14:12:00')

    def test_hour_uses_first_record(self):
        _, result = self.select('10\u670820\u65e5\u4e0b\u5348\u4e24\u70b9\u5408\u80a5\u964d\u96e8')
        self.assertEqual(result['matched_time'],'2026-10-20T14:06:00')
        self.assertEqual(result['precision'],'hour')

    def test_first_frame_crosses_midnight(self):
        paths, result = self.select('\u6628\u59290\u70b9\u5408\u80a5\u4e0b\u96e8\u5417')
        self.assertEqual([p.stem for p in paths],['20261019_234800','20261019_235400','20261020_000000'])
        self.assertEqual(result['frame_interval_seconds'],[360,360])

    def test_missing_date_hour_and_history(self):
        for text in ['10\u670818\u65e514\u70b9\u5408\u80a5\u964d\u96e8','10\u670820\u65e513\u70b9\u5408\u80a5\u964d\u96e8','10\u670819\u65e523\u70b9\u5408\u80a5\u964d\u96e8']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.select(text)

    def test_language_and_invalid_requests(self):
        for text in ['14\u70b9\u5408\u80a5\u964d\u96e8','10\u670820\u65e5\u5408\u80a5\u964d\u96e8','2026\u5e742\u670830\u65e514\u70b9\u5408\u80a5\u964d\u96e8',
                     '\u660e\u592914\u70b9\u5408\u80a5\u964d\u96e8','10\u670820\u65e514\u70b9\u523015\u70b9\u5408\u80a5\u964d\u96e8','10\u670820\u65e525\u70b9\u5408\u80a5\u964d\u96e8','10\u670820\u65e514:00-15:00\u5408\u80a5\u964d\u96e8']:
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_time(text,NOW)
        self.assertIsNone(parse_time('\u5408\u80a5\u4e0b\u96e8\u5417',NOW))
        self.assertEqual(parse_time('\u6628\u5929\u4e0a\u5348\u4e5d\u70b9\u534a\u5408\u80a5\u964d\u96e8',NOW)['requested_time'],'2026-10-20T09:30:00')
        self.assertEqual(parse_time('20261020_141200 \u5408\u80a5\u964d\u96e8',NOW)['precision'],'minute')
        self.assertEqual(parse_time('10\u670820\u65e514:12:30\u5408\u80a5\u964d\u96e8',NOW)['requested_time'],'2026-10-20T14:12:30')
        self.assertEqual(parse_time('\u6628\u5929\u4e24\u70b9\u4e00\u523b\u5408\u80a5\u964d\u96e8',NOW)['requested_time'],'2026-10-20T02:15:00')

    def test_no_skipping_missing_days(self):
        for path in self.root.rglob('20261019*.png'):
            path.rename(path.with_name(path.name.replace('20261019','20261018')))
        build_index(self.root,self.index)
        with self.assertRaisesRegex(ValueError,'missing day'):
            self.select('10\u670820\u65e50\u70b9\u5408\u80a5\u964d\u96e8')

    def test_duplicate_timestamp_rejected(self):
        (self.root/'20261020_141200.png').touch()
        with self.assertRaisesRegex(ValueError,'Duplicate timestamp'):
            build_index(self.root,self.index)

    def test_catalog_lists_one_real_day_and_defaults_to_playable_day(self):
        catalog=self.archive.catalog('2026-10-20')
        self.assertTrue(all(row['time'].startswith('2026-10-20') for row in catalog['frames']))
        self.assertEqual(len(catalog['frames']),5)
        self.assertEqual(self.archive.catalog()['date'],'2026-10-20')
        for day in ['2026-10-22','../../etc','2026-02-30']:
            with self.assertRaises(ValueError):
                self.archive.catalog(day)

    def test_frame_lookup_does_not_require_three_frames_and_rejects_traversal(self):
        self.assertEqual(self.archive.frame('2026-10-19T23:48:00').stem,'20261019_234800')
        for stamp in ['../../secret','2026-10-20T15:00:00',None,{}]:
            with self.assertRaises(ValueError):
                self.archive.frame(stamp)

    def test_stale_or_escaping_path_rejected(self):
        data = json.loads(self.index.read_text())
        data['entries'][0]['path']='../outside.png'
        self.index.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError,'unavailable'):
            self.select('10\u670820\u65e50\u70b9\u5408\u80a5\u964d\u96e8')

if __name__=='__main__':
    unittest.main()
