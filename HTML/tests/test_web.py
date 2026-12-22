"""HTML 适配层契约；仅在得到许可后从项目根目录执行 unittest discover。"""
import json
import sys
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from tempfile import TemporaryDirectory

WEB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(WEB), str(WEB.parent)]

from dashboard import Dashboard, RequestError
from faceid.member_c import SimulationMatcher
from server import make_server


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.app = Dashboard()
        self.info = self.app.get('/api/overview', {})
        self.uid = self.info['identities'][0]
        self.normal = next(p['id'] for p in self.info['samples']
                           if p['user'] == self.uid and p['condition'] == 'normal')
        self.pair = {'user_id': self.uid, 'sample_id': self.normal}

    def test_only_public_metadata(self):
        self.assertTrue(self.info['synthetic'])
        self.assertNotIn('embedding', self.info['samples'][0])
        self.assertNotIn('gallery', self.info)
        json.dumps(self.info, allow_nan=False)

    def test_ranking_and_unknown_person(self):
        identify = '/api/baseline/identify'
        result = self.app.post(identify, self.pair)
        self.assertEqual(self.uid, result['ranking'][0][0])
        self.assertTrue(result['accepted'])
        stranger = next(p for p in self.info['samples'] if p['condition'] == 'intruder')
        result = self.app.post(identify, {'user_id': stranger['user'], 'sample_id': stranger['id']})
        self.assertFalse(result['accepted'])
        with self.assertRaises(RequestError):
            self.app.post(identify, dict(self.pair, user_id='not-enrolled'))
        with self.assertRaises(RequestError):
            self.app.post(identify, dict(self.pair, user_id=self.info['identities'][1]))

    def test_invalid_probe_cannot_revoke(self):
        with self.assertRaises(RequestError):
            self.app.post('/api/scheme-a/revoke', dict(self.pair, sample_id='missing'))
        self.assertTrue(self.app.get('/api/scheme-a/status', self.pair)['active'])

    def test_template_cycle(self):
        before = self.app.get('/api/scheme-a/status', self.pair)
        revoked = self.app.post('/api/scheme-a/revoke', self.pair)
        self.assertFalse(revoked['accepted'])
        self.assertIsNone(revoked['score'])
        self.assertIsNone(revoked['version'])
        self.assertEqual(revoked['archived'], 1)
        with self.assertRaises(RequestError):
            self.app.post('/api/scheme-a/revoke', self.pair)
        after = self.app.post('/api/scheme-a/reissue', self.pair)
        self.assertGreater(after['version'], before['version'])
        self.assertEqual(len(after['history']), 2)
        self.assertTrue(self.app.post('/api/baseline/identify', self.pair)['accepted'])

    def test_alternative_and_consent(self):
        route = '/api/scheme-b/verify'
        for method in ('card', 'manual'):
            for valid in (True, False):
                r = self.app.post(route, {'user_id': self.uid, 'method': method, 'valid': valid})
                self.assertIs(r['granted'], valid)
                self.assertFalse(r['uses_biometrics'])
                self.assertIsNone(r['score'])
        r = self.app.post(route, dict(self.pair, method='face', consent=False, notice=True))
        self.assertFalse(r['granted'])
        self.assertIsNone(r['score'])
        with self.assertRaises(RequestError):
            self.app.post(route, {'user_id': self.uid, 'method': 'card', 'valid': 'false'})

    def test_gray_zone_one_review(self):
        request = dict(user_id=self.uid, sample_id='gray', method='face', consent=True, notice=True)
        result = self.app.post('/api/scheme-b/verify', request)
        self.assertFalse(result['granted'])
        self.assertEqual(result['route'], 'manual_review')
        body = {'event_id': result['event_id'], 'valid': True}
        decision = self.app.post('/api/scheme-b/review', body)
        self.assertTrue(decision['granted'])
        self.assertEqual(len(decision['events']), 2)
        self.assertNotIn('claimed_user_id', decision['events'][0])
        with self.assertRaises(RequestError):
            self.app.post('/api/scheme-b/review', body)

    def test_plaintext_never_returns_ciphertext(self):
        self.app.matcher = SimulationMatcher()
        result = self.app.post('/api/scheme-c/compare', self.pair)
        self.assertFalse(result['is_secure'])
        self.assertNotIn('preview_hex', result)
        self.assertNotIn('artifact_bytes', result)

    def test_missing_snapshot_does_not_stop_interaction(self):
        with TemporaryDirectory() as directory:
            service = Dashboard(root=Path(directory))
            self.assertIsNone(service.get('/api/overview', {})['evaluation'])
            self.assertTrue(service.post('/api/baseline/identify', self.pair)['accepted'])


    def test_real_photo_library_drives_schemes_a_b_c(self):
        v1 = [1.0] + [0.0] * 511
        v2 = [0.0, 1.0] + [0.0] * 510
        payload = {
            "version": 1,
            "profiles": [
                {"id": "p_real_a", "name": "真实甲", "embedding": v1, "samples": 2, "liveness_level": "upload", "updated_at": "2026-12-22T00:00:00Z"},
                {"id": "p_real_b", "name": "真实乙", "embedding": v2, "samples": 1, "liveness_level": "camera", "updated_at": "2026-12-22T00:00:00Z"},
            ],
        }
        with TemporaryDirectory() as directory:
            root = Path(directory)
            local = root / "HTML" / ".local"
            local.mkdir(parents=True)
            (local / "real_profiles.json").write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            app = Dashboard(root=root)
            info = app.get('/api/overview', {})
            self.assertEqual(len(info['real_profiles']), 2)
            uid = next(p['uid'] for p in info['real_profiles'] if p['profile_id'] == 'p_real_a')
            self_sid = 'real-self:p_real_a'
            cross_sid = 'real-cross:p_real_a:p_real_b'
            a = app.get('/api/scheme-a/status', {'user_id': uid, 'sample_id': self_sid})
            self.assertEqual(a['data_source'], 'real_photo_library')
            self.assertEqual(a['threshold'], 0.23)
            self.assertTrue(a['accepted'])
            revoked = app.post('/api/scheme-a/revoke', {'user_id': uid, 'sample_id': self_sid})
            self.assertEqual(revoked['status'], 'revoked')
            reissued = app.post('/api/scheme-a/reissue', {'user_id': uid, 'sample_id': self_sid})
            self.assertEqual(reissued['version'], 2)
            b = app.post('/api/scheme-b/verify', {'user_id': uid, 'sample_id': cross_sid, 'method': 'face', 'consent': True, 'notice': True})
            self.assertFalse(b['granted'])
            self.assertEqual(b['threshold'], 0.22)
            self.assertEqual(b['data_source'], 'real_photo_library')
            gray = app.post('/api/scheme-b/verify', {'user_id': uid, 'sample_id': 'gray', 'method': 'face', 'consent': True, 'notice': True})
            self.assertEqual(gray['route'], 'manual_review')
            self.assertTrue(gray['can_review'])
            reviewed = app.post('/api/scheme-b/review', {'event_id': gray['event_id'], 'valid': True})
            self.assertTrue(reviewed['granted'])
            c = app.post('/api/scheme-c/compare', {'user_id': uid, 'sample_id': self_sid})
            self.assertEqual(c['data_source'], 'real_photo_library')
            self.assertEqual(c['threshold'], 0.22)
            self.assertTrue(c['accepted'])
            combo = app.get('/api/combined/status', {'user_id': uid})
            self.assertEqual(combo['data_source'], 'real_photo_library')
            self.assertTrue(combo['active'])
            verified = app.post('/api/combined/verify', {'user_id': uid, 'sample_id': self_sid, 'method': 'face', 'consent': True, 'notice': True})
            self.assertTrue(verified['granted'])
            self.assertEqual(verified['threshold'], 0.23)
            self.assertTrue(verified['c_result']['used'])
            revoked_combo = app.post('/api/combined/revoke', {'user_id': uid})
            self.assertFalse(revoked_combo['active'])
            blocked = app.post('/api/combined/verify', {'user_id': uid, 'sample_id': self_sid, 'method': 'face', 'consent': True, 'notice': True})
            self.assertFalse(blocked['granted'])
            self.assertEqual(blocked['route'], 'identity_revoked')
            card = app.post('/api/combined/verify', {'user_id': uid, 'method': 'card', 'valid': True})
            self.assertTrue(card['granted'])
            self.assertFalse(card['uses_biometrics'])
            reissued_combo = app.post('/api/combined/reissue', {'user_id': uid})
            self.assertTrue(reissued_combo['active'])
            self.assertGreater(reissued_combo['version'], 1)
            restored = app.post('/api/combined/verify', {'user_id': uid, 'sample_id': self_sid, 'method': 'face', 'consent': True, 'notice': True})
            self.assertTrue(restored['granted'])


class LocalServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.http = make_server(0)
        cls.worker = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.worker.join(3)

    def request(self, path, method='GET', data=None, **headers):
        conn = HTTPConnection(*self.http.server_address, timeout=5)
        try:
            conn.request(method, path, body=data, headers=headers)
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_assets_and_health(self):
        self.assertEqual(self.http.server_address[0], '127.0.0.1')
        for path in ('/', '/css/style.css', '/js/app.js', '/js/face.js', '/assets/logo.svg'):
            self.assertEqual(self.request(path)[0], 200, path)
        self.assertTrue(json.loads(self.request('/api/health')[1])['ok'])
        for path in ('/server.py', '/README.md', '/faceid/config.py'):
            self.assertEqual(self.request(path)[0], 404, path)

    def test_http_json(self):
        headers = {'Content-Type': 'application/json'}
        url = '/api/baseline/identify'
        self.assertEqual(self.request(url, 'POST', b'[]', **headers)[0], 400)
        self.assertEqual(self.request(url, 'POST', b'{', **headers)[0], 400)
        self.assertEqual(self.request(url, 'POST', b'{}', Origin='https://example.org', **headers)[0], 403)
        info = json.loads(self.request('/api/overview')[1])
        sample = info['samples'][0]
        body = json.dumps({'user_id': sample['user'], 'sample_id': sample['id']})
        status, data = self.request(url, 'POST', body, **headers)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(data)['accepted'])


if __name__ == '__main__':
    unittest.main()
