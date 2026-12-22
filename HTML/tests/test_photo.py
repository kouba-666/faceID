"""Tests for real-photo recognition, liveness and local profile storage.

Uses only public LFW photos already present in the project.  No user photos are
read or written; profile writes go to a temporary directory.
"""
import base64
import io
import json
import sys
import tempfile
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path

from PIL import Image

WEB = Path(__file__).resolve().parents[1]
ROOT = WEB.parent
sys.path[:0] = [str(WEB), str(ROOT)]

from dashboard import Dashboard
from photo_service import PhotoError, PhotoService
from server import make_server
from faceid.member_a.lfw_data import scan_lfw


def png_data_url(path: Path) -> str:
    with Image.open(path) as source:
        image = source.convert('RGB')
    buffer = io.BytesIO()
    image.save(buffer, format='PNG', compress_level=1)
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')


class PhotoServiceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ids = scan_lfw()
        cls.same_id = cls.ids[4]
        cls.other_id = cls.ids[0]
        cls.first = png_data_url(cls.same_id.image_paths[0])
        cls.second = png_data_url(cls.same_id.image_paths[1])
        cls.other = png_data_url(cls.other_id.image_paths[0])
        blank = Image.new('RGB', (256, 256), (230, 230, 230))
        buffer = io.BytesIO()
        blank.save(buffer, format='PNG')
        cls.blank = 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode('ascii')

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.service = PhotoService(root=ROOT, local_dir=Path(self.temp.name))

    def tearDown(self):
        self.temp.cleanup()

    def test_status_models_available_without_profiles(self):
        status = self.service.status()
        self.assertTrue(status['available'])
        self.assertTrue(status['backend']['arcface_present'])
        self.assertTrue(status['backend']['faceliveness_present'])
        self.assertEqual(status['profiles_count'], 0)
        self.assertEqual(status['profiles'], [])
        self.assertNotIn('embedding', json.dumps(status))

    def test_consent_name_and_threshold_validation(self):
        with self.assertRaises(PhotoError) as ctx:
            self.service.identify(consent=False, image_data_url=self.first)
        self.assertEqual(ctx.exception.status, 400)
        with self.assertRaises(PhotoError):
            self.service.enroll(name='', consent=True, image_data_url=self.first)
        with self.assertRaises(PhotoError):
            self.service.enroll(name='x' * 25, consent=True, image_data_url=self.first)
        with self.assertRaises(PhotoError):
            self.service.identify(consent=True, image_data_url=self.first, threshold=0.99)
        with self.assertRaises(PhotoError):
            self.service.enroll(name='我', consent=True, image_data_url='data:image/png;base64,AAAA')

    def test_enroll_append_identify_persist_and_delete(self):
        enrolled = self.service.enroll(name='我', consent=True, image_data_url=self.first)
        self.assertEqual(enrolled['status'], 'enrolled')
        self.assertTrue(enrolled['passed'])
        self.assertEqual(enrolled['profile']['name'], '我')
        self.assertEqual(enrolled['profile']['samples'], 1)
        self.assertTrue(enrolled['liveness']['passed'])
        self.assertEqual(enrolled['liveness']['mode'], 'upload')
        self.assertNotIn('embedding', json.dumps(enrolled, ensure_ascii=False))

        updated = self.service.enroll(name='我', consent=True, image_data_url=self.second)
        self.assertEqual(updated['status'], 'updated')
        self.assertEqual(updated['profile']['samples'], 2)

        matched = self.service.identify(consent=True, image_data_url=self.second)
        self.assertEqual(matched['status'], 'matched')
        self.assertTrue(matched['passed'])
        self.assertEqual(matched['matched_profile']['name'], '我')
        self.assertGreater(matched['score'], 0.40)
        self.assertEqual(matched['matches'][0]['name'], '我')
        self.assertTrue(matched['liveness']['passed'])
        self.assertNotIn('embedding', json.dumps(matched, ensure_ascii=False))

        unknown = self.service.identify(consent=True, image_data_url=self.other)
        self.assertEqual(unknown['status'], 'unknown')
        self.assertFalse(unknown['passed'])
        self.assertIsNone(unknown['matched_profile'])
        self.assertLess(unknown['score'], 0.25)

        reloaded = PhotoService(root=ROOT, local_dir=Path(self.temp.name))
        self.assertEqual(reloaded.status()['profiles_count'], 1)
        self.assertEqual(reloaded.status()['profiles'][0]['samples'], 2)
        self.assertNotIn('embedding', json.dumps(reloaded.status()))

        deleted = self.service.delete_profile(enrolled['profile']['id'])
        self.assertEqual(deleted['status'], 'deleted')
        self.assertEqual(deleted['profiles_count'], 0)
        self.assertEqual(self.service.status()['profiles_count'], 0)

    def test_no_face_and_high_liveness_threshold_block_enrollment(self):
        no_face = self.service.enroll(name='我', consent=True, image_data_url=self.blank)
        self.assertEqual(no_face['status'], 'no_face')
        self.assertFalse(no_face['passed'])
        self.assertEqual(self.service.status()['profiles_count'], 0)

        strict = PhotoService(root=ROOT, local_dir=Path(self.temp.name), liveness_threshold=0.9999)
        rejected = strict.enroll(name='我', consent=True, image_data_url=self.first)
        self.assertEqual(rejected['status'], 'liveness_failed')
        self.assertFalse(rejected['passed'])
        self.assertEqual(rejected['liveness']['mode'], 'upload')
        self.assertEqual(strict.status()['profiles_count'], 0)
        # A failed enrollment must never persist an embedding.
        self.assertFalse((Path(self.temp.name) / 'real_profiles.json').exists())

        blocked = strict.identify(consent=True, image_data_url=self.first)
        self.assertEqual(blocked['status'], 'no_profiles')

    def test_liveness_session_cannot_be_used_until_passed(self):
        enrolled = self.service.enroll(name='我', consent=True, image_data_url=self.first)
        self.assertEqual(enrolled['status'], 'enrolled')
        started = self.service.start_liveness(consent=True)
        self.assertEqual(len(started['challenges']), 3)
        self.assertTrue(set(started['challenges']).issubset({'blink', 'turn_left', 'turn_right', 'open_mouth'}))
        frame = self.service.process_liveness_frames(
            started['session_id'], [{'timestamp_ms': 0, 'image_data_url': self.first}]
        )
        self.assertEqual(frame['status'], 'in_progress')
        self.assertEqual(frame['face_count'], 1)
        self.assertIsNotNone(frame['liveness_score'])
        self.assertFalse(frame['done'])
        with self.assertRaises(PhotoError) as ctx:
            self.service.identify(consent=True, liveness_session_id=started['session_id'])
        self.assertEqual(ctx.exception.status, 409)
        self.assertEqual(self.service.status()['profiles_count'], 1)
        with self.assertRaises(PhotoError):
            self.service.process_liveness_frames(started['session_id'], [])


class PhotoHttpIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        ids = scan_lfw()
        cls.same_first = png_data_url(ids[4].image_paths[0])
        cls.other = png_data_url(ids[0].image_paths[0])
        cls.http = make_server(0)
        cls.http.dashboard.photo_service = PhotoService(root=ROOT, local_dir=Path(cls.temp.name))
        cls.worker = threading.Thread(target=cls.http.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.worker.join(3)
        cls.temp.cleanup()

    def request(self, path, method='GET', body=None):
        conn = HTTPConnection(*self.http.server_address, timeout=30)
        try:
            headers = {'Content-Type': 'application/json'} if body is not None else {}
            raw = json.dumps(body).encode('utf-8') if body is not None else None
            conn.request(method, path, body=raw, headers=headers)
            response = conn.getresponse()
            payload = response.read()
            return response.status, payload
        finally:
            conn.close()

    def test_photo_asset_and_large_photo_api_request(self):
        status, body = self.request('/js/photo.js')
        self.assertEqual(status, 200)
        self.assertGreater(len(body), 1000)
        status, body = self.request('/api/photo/status')
        self.assertEqual(status, 200)
        info = json.loads(body)
        self.assertTrue(info['available'])
        self.assertGreater(len(self.same_first), 64 * 1024)  # requires raised photo body limit
        enroll_body = {'name': '我', 'consent': True, 'image_data_url': self.same_first}
        status, body = self.request('/api/photo/enroll', 'POST', enroll_body)
        self.assertEqual(status, 200, body[:200])
        enrolled = json.loads(body)
        self.assertEqual(enrolled['status'], 'enrolled')
        identify_body = {'consent': True, 'image_data_url': self.other, 'threshold': 0.40}
        status, body = self.request('/api/photo/identify', 'POST', identify_body)
        self.assertEqual(status, 200, body[:200])
        result = json.loads(body)
        self.assertEqual(result['status'], 'unknown')
        self.assertFalse(result['passed'])

    def test_photo_enroll_requires_consent(self):
        body = {'name': '我', 'consent': False, 'image_data_url': self.same_first}
        status, payload = self.request('/api/photo/enroll', 'POST', body)
        self.assertEqual(status, 400)
        error = json.loads(payload)
        self.assertFalse(error['ok'])
        self.assertIn('同意', error['error'])


if __name__ == '__main__':
    unittest.main()
