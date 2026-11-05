#!/usr/bin/env python3
"""Check asset integrity and protection of existing files (CPU only)."""
import hashlib
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import zipfile

spec = importlib.util.spec_from_file_location('assets', Path(__file__).resolve().parents[1] / 'scripts/download_assets.py')
assets = importlib.util.module_from_spec(spec)
spec.loader.exec_module(assets)


class InstallTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / 'repo'
        self.root.mkdir()
        self.zip = Path(self.tmp.name) / 'assets.zip'
        self.content = b'checkpoint fixture'
        self.rel = 'weights/test.pth'
        self.record = {'bytes': len(self.content), 'sha256': hashlib.sha256(self.content).hexdigest()}
        with zipfile.ZipFile(self.zip, 'w') as zf:
            zf.writestr('UQ_INR/' + self.rel, self.content)
            zf.writestr('UQ_INR/src/registration.py', 'archived source must not be installed')

    def test_only_assets_and_idempotent(self):
        source = self.root / 'src/registration.py'
        source.parent.mkdir()
        source.write_text('current scientific source')
        entries = {self.rel: self.record}
        self.assertEqual(assets.extract_assets(self.zip, self.root, entries)['installed'], 1)
        self.assertEqual(assets.extract_assets(self.zip, self.root, entries)['already_present'], 1)
        self.assertEqual(source.read_text(), 'current scientific source')
        self.assertEqual((self.root / self.rel).read_bytes(), self.content)

    def test_conflicting_asset_is_preserved(self):
        target = self.root / self.rel
        target.parent.mkdir()
        target.write_bytes(b'existing local checkpoint')
        with self.assertRaises(ValueError):
            assets.extract_assets(self.zip, self.root, {self.rel: self.record})
        self.assertEqual(target.read_bytes(), b'existing local checkpoint')

    def test_bad_member_hash_is_not_installed(self):
        bad = dict(self.record, sha256='0' * 64)
        with self.assertRaises(ValueError):
            assets.extract_assets(self.zip, self.root, {self.rel: bad})
        self.assertFalse((self.root / self.rel).exists())

    def test_missing_member_and_traversal(self):
        for rel in ['weights/missing.pth', '../outside.pth', '/absolute.pth']:
            with self.assertRaises(ValueError):
                assets.extract_assets(self.zip, self.root, {rel: self.record})

    def test_symlink_escape(self):
        outside = Path(self.tmp.name) / 'outside'
        outside.mkdir()
        (self.root / 'weights').symlink_to(outside, target_is_directory=True)
        with self.assertRaises(ValueError):
            assets.extract_assets(self.zip, self.root, {self.rel: self.record})
        self.assertFalse((outside / 'test.pth').exists())

    def test_archive_hash_and_offline_missing(self):
        archive = dict(filename=self.zip.name, bytes=self.zip.stat().st_size,
                       sha256=assets.digest(self.zip), url='unused')
        self.assertEqual(assets.obtain_archive(archive, self.zip.parent, True), self.zip)
        with self.assertRaises(ValueError):
            assets.obtain_archive(dict(archive, sha256='0' * 64), self.zip.parent, True)
        with self.assertRaises(FileNotFoundError):
            assets.obtain_archive(dict(archive, filename='absent.zip'), self.zip.parent, True)

    def test_selection_excludes_source_and_documentation(self):
        manifest = {p: self.record for p in [self.rel, assets.BACKBONE,
                    'src/registration.py', 'README.md', 'data/README.md',
                    'data/example/image.png', 'simulated data/real_backgrounds/one.tif']}
        self.assertEqual(set(assets.asset_paths('weights', manifest)), {self.rel, assets.BACKBONE})
        self.assertEqual(set(assets.asset_paths('datasets', manifest)),
                         {'data/example/image.png', 'simulated data/real_backgrounds/one.tif'})

    def test_download_is_verified_before_publish(self):
        body = self.zip.read_bytes()
        archive = dict(filename='download.zip', bytes=len(body),
                       sha256=hashlib.sha256(body).hexdigest(), url='https://example.invalid/asset')
        with mock.patch.object(assets.urllib.request, 'urlopen', return_value=io.BytesIO(body)):
            path = assets.obtain_archive(archive, self.zip.parent, False)
        self.assertEqual(path.read_bytes(), body)
        self.assertFalse(path.with_name(path.name + '.part').exists())

    def test_bad_download_never_becomes_final_archive(self):
        body = self.zip.read_bytes()
        archive = dict(filename='bad.zip', bytes=len(body), sha256='0' * 64,
                       url='https://example.invalid/asset')
        with mock.patch.object(assets.urllib.request, 'urlopen', return_value=io.BytesIO(body)):
            with self.assertRaises(ValueError):
                assets.obtain_archive(archive, self.zip.parent, False)
        self.assertFalse((self.zip.parent / 'bad.zip').exists())


if __name__ == '__main__':
    unittest.main()
