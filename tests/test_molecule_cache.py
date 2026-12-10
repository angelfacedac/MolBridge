"""持久化缓存跨次复用、增量写回和失效重建。"""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from method.data import molecule_motifs, prepare_molecule_cache
from method.data.cache import CACHE_FILENAME, CACHE_VERSION


class MoleculeCacheTests(unittest.TestCase):
    def test_new_molecule_is_saved_and_old_entries_remain(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / CACHE_FILENAME
            first = prepare_molecule_cache(root, ["CCCOCC", "N", "CCCOCC"])
            self.assertEqual(set(first), {"CCCOCC", "N"})
            initial_file = path.read_bytes()

            with patch("method.data.cache.molecule_motifs", side_effect=AssertionError("已有分子不应重建")):
                loaded = prepare_molecule_cache(root, ["CCCOCC"])
            self.assertEqual(path.read_bytes(), initial_file)
            torch.testing.assert_close(loaded["CCCOCC"], first["CCCOCC"], rtol=0, atol=0)

            with patch("method.data.cache.molecule_motifs", wraps=molecule_motifs) as build:
                prepare_molecule_cache(root, ["CCCOCC", "CC"])
                build.assert_called_once_with("CC")
            with patch("method.data.cache.molecule_motifs", side_effect=AssertionError("新增分子应已写回")):
                loaded = prepare_molecule_cache(root, ["CCCOCC", "N", "CC"])
            self.assertEqual(set(loaded), {"CCCOCC", "N", "CC"})
            for key, graph in loaded.items():
                torch.testing.assert_close(graph, molecule_motifs(key), rtol=0, atol=0)

    def test_version_change_rebuilds_requested_graphs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            prepare_molecule_cache(root, ["CO"])
            with patch("method.data.cache.CACHE_VERSION", CACHE_VERSION + 1):
                with patch("method.data.cache.molecule_motifs", wraps=molecule_motifs) as build:
                    prepare_molecule_cache(root, ["CO"])
                    build.assert_called_once_with("CO")
                payload = torch.load(root / CACHE_FILENAME, weights_only=True)
                self.assertEqual(payload["version"][0], CACHE_VERSION + 1)

    def test_build_failure_preserves_existing_file(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / CACHE_FILENAME
            prepare_molecule_cache(root, ["CO"])
            previous = path.read_bytes()
            with patch("method.data.cache.molecule_motifs", side_effect=ValueError("无法解析")):
                with self.assertRaisesRegex(ValueError, "新分子"):
                    prepare_molecule_cache(root, ["CO", "新分子"])
            self.assertEqual(path.read_bytes(), previous)
