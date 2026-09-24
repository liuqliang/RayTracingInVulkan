import unittest
from check_dual_anyhit import analyze, validate_ppm


class DualAnyHitTests(unittest.TestCase):
    def test_image(self):
        pixels = [255,0,0]*16 + [0,255,0]*16
        text = 'P3\n# probe\n32 1\n255\n' + ' '.join(map(str,pixels))
        self.assertEqual(validate_ppm(text)['pixels'],32)
        with self.assertRaises(ValueError):
            validate_ppm(text.replace('255 0 0','0 0 255',1))
        with self.assertRaises(ValueError):
            validate_ppm(text + ' 0')

    def test_log(self):
        log = 'RTV: Dual AnyHit stage A=10 B=11\n'
        for i, (sid, mask) in enumerate([(10,'0x0000ffff'),(11,'0xffff0000')]):
            identity = f'owner_hw_sid=0 warp_uid=12 dynamic_warp_id=0 cohort_index={i} cohort_shader_id={sid} cohort_lane_mask={mask}'
            log += f'RTCORE_SHADER_CONTINUATION_CALL_FRAME_LAUNCH {identity} cohort_count=2 validated_entry_stage=any_hit dispatch_phase=service launch_cycle={100+i*100}\n'
            log += f'RTCORE_SHADER_CONTINUATION_CALL_FRAME_RETURN {identity} cohort_reason=3 return_cycle={150+i*100} body_issue_count=50\n'
        log += 'gpu_sim_cycle = 400\n'
        self.assertEqual(analyze(log)['a_return_to_all_ah_return'],100)
        for broken in [log.replace('warp_uid=12','warp_uid=13',1),
                       log.replace('0xffff0000','0x0000ffff'),
                       log.replace('stage A=10 B=11','stage A=10 B=10'),
                       log + 'SBT_METADATA_FAULT',
                       log.replace('shader_id=11','shader_id=10')]:
            with self.assertRaises(ValueError):
                analyze(broken)


if __name__ == '__main__':
    unittest.main()
