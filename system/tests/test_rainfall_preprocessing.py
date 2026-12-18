"""Run: python -m unittest discover -s system/tests -v"""
import unittest
import numpy as np

from system.rainfall_recognition import (ROOT, build_tiles, quantify_city, read_json,
                                        model_area_features, aggregate_overlapping_tiles, PreparedRadar)


class CityPreprocessingTests(unittest.TestCase):
    def setUp(self):
        self.config = read_json(ROOT/'rainfall_config.json')

    def test_real_temporal_channels_and_current_frame_features(self):
        mask = np.ones((40,40), dtype=bool)
        valid = np.ones_like(mask)
        frames = [PreparedRadar(str(i),np.zeros((40,40,3),dtype='uint8'),
                                np.full((40,40),v,dtype='float32'),valid.copy())
                  for i,v in enumerate((20.,35.,50.))]
        frames[0].valid_color[0,0] = False
        records, images = build_tiles(frames[2].dbz,valid,mask,self.config,history=frames[:2])
        self.assertEqual(len(images),1)
        rgb=images[0]
        self.assertLess(rgb[1,1,0],rgb[1,1,1])
        self.assertLess(rgb[1,1,1],rgb[1,1,2])
        self.assertEqual(rgb[0,0,0],0)
        self.assertGreater(rgb[0,0,2],0)
        np.testing.assert_array_equal(records[0]['mlp_features'],model_area_features(rgb))
        self.assertAlmostEqual(records[0]['mean_dbz'],50.)

    def test_area_denominator_excludes_padding(self):
        mask = np.zeros((40,40),dtype=bool)
        mask[5:9,8:13] = True
        dbz = np.full(mask.shape,35.,dtype='float32')
        stats, echo = quantify_city(dbz,np.ones_like(mask),mask)
        self.assertEqual(stats['city_pixels'],20)
        self.assertEqual(stats['echo_ratio'],1.)
        self.assertEqual(stats['cumulative_area_ratios']['35'],1.)
        self.assertEqual(int(echo.sum()),20)

    def test_other_cities_cannot_change_features_or_model_tiles(self):
        mask = np.zeros((60,70),dtype=bool)
        mask[10:45,10:55] = True
        mask[20:30,20:30] = False
        original = np.full(mask.shape,30.,dtype='float32')
        changed = original.copy()
        changed[~mask] = 75.
        valid = np.ones_like(mask)
        stats1, _ = quantify_city(original,valid,mask)
        stats2, _ = quantify_city(changed,valid,mask)
        self.assertEqual(stats1,stats2)
        records1, images1 = build_tiles(original,valid,mask,self.config)
        records2, images2 = build_tiles(changed,valid,mask,self.config)
        self.assertEqual(records1,records2)
        for a,b in zip(images1,images2):
            np.testing.assert_array_equal(a,b)
            self.assertEqual(a.shape,(40,40,3))
            np.testing.assert_array_equal(a[:,:,0],a[:,:,2])

    def test_fixed_grid_and_overlap_aggregation_count_each_pixel_once(self):
        mask = np.ones((83,91),dtype=bool)
        mask[10:30,10:30] = False
        dbz = np.full(mask.shape,25.,dtype='float32')
        records, _ = build_tiles(dbz,np.ones_like(mask),mask,self.config)
        coverage = np.zeros(mask.shape,dtype=bool)
        for record in records:
            left,top,right,bottom = record['bbox']
            self.assertEqual(left % 20,0)
            self.assertEqual(top % 20,0)
            self.assertEqual((right-left,bottom-top),(40,40))
            coverage[top:bottom,left:right] |= mask[top:bottom,left:right]
        probs = np.tile([.1,.2,.3,.2,.2],(len(records),1))
        aggregate, pixels, weights = aggregate_overlapping_tiles(records,probs,mask)
        self.assertEqual(pixels,int(coverage.sum()))
        self.assertAlmostEqual(sum(weights),pixels)
        np.testing.assert_allclose(aggregate,probs[0])
        self.assertGreater(sum(r['city_pixels'] for r in records),pixels)

    def test_mlp_uses_training_thresholds_and_full_tile_denominator(self):
        rgb = np.zeros((40,40,3),dtype='uint8')
        rgb[:10,:10,:] = 153
        np.testing.assert_array_equal(model_area_features(rgb),
                                      np.array([.0625,.0625,.0625,.0625,0],dtype='float32'))

    def test_overlap_probability_mean_matches_pixel_calculation(self):
        mask = np.ones((40,60),dtype=bool)
        records = [dict(bbox=[0,0,40,40]),dict(bbox=[20,0,60,40])]
        probs = np.array([[1,0,0,0,0],[0,1,0,0,0]])
        aggregate,pixels,weights = aggregate_overlapping_tiles(records,probs,mask)
        self.assertEqual(pixels,2400)
        self.assertEqual(weights,[1200.,1200.])
        np.testing.assert_allclose(aggregate,[.5,.5,0,0,0])

    def test_city_edge_coverage_is_filtered(self):
        mask = np.zeros((40,40),dtype=bool)
        mask[:5,:5] = True
        records,_ = build_tiles(np.full(mask.shape,35.),np.ones_like(mask),mask,self.config)
        self.assertEqual(records[0]['status'],'low_city_coverage')

    def test_training_crop_excludes_legend_and_lower_map_strip(self):
        mask = np.zeros((859,960),dtype=bool)
        mask[760:,:] = True
        records,images = build_tiles(np.full(mask.shape,35.),np.ones_like(mask),mask,self.config)
        self.assertEqual(records,[])
        self.assertEqual(images,[])

    def test_invalid_colors_never_become_echoes(self):
        mask = np.ones((40,40),dtype=bool)
        records, images = build_tiles(np.full(mask.shape,70.),np.zeros_like(mask),mask,self.config)
        self.assertEqual(records[0]['status'],'no_valid_echo')
        self.assertFalse(images[0].any())

    def test_sparse_and_tiny_regions_not_forced_into_five_classes(self):
        mask = np.ones((40,40),dtype=bool)
        dbz = np.zeros(mask.shape)
        dbz[0,0] = 45
        records, _ = build_tiles(dbz,np.ones_like(mask),mask,self.config)
        self.assertEqual(records[0]['status'],'below_echo_threshold')
        mask[:] = False
        mask[0,0] = True
        records, _ = build_tiles(dbz,np.ones_like(mask),mask,self.config)
        self.assertEqual(records[0]['status'],'insufficient_city_pixels')

    def test_empty_mask_rejected(self):
        mask = np.zeros((40,40),dtype=bool)
        with self.assertRaises(ValueError):
            build_tiles(np.zeros(mask.shape),mask,mask,self.config)


if __name__ == '__main__':
    unittest.main()
