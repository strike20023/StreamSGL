import os
import unittest
from unittest.mock import patch

from streamsgl.config import setting
from streamsgl.transport import Engine


class SettingsTest(unittest.TestCase):
    @patch.dict(os.environ, {}, clear=True)
    def test_legacy_settings(self):
        self.assertIsNone(setting("MODEL"))
        os.environ["PRELUDE_MODEL"] = "old"
        self.assertEqual(setting("MODEL"), "old")
        os.environ["STREAMSGL_MODEL"] = "new"
        self.assertEqual(setting("MODEL"), "new")

    @patch.dict(os.environ, {"PRELUDE_ENGINE_PORT": "19000"}, clear=True)
    def test_endpoint_precedence(self):
        self.assertEqual(Engine().url, "http://127.0.0.1:19000")
        os.environ["STREAMSGL_ENGINE_PORT"] = "19001"
        self.assertEqual(Engine().url, "http://127.0.0.1:19001")
        os.environ["STREAMSGL_ENDPOINT"] = "http://localhost:19002"
        self.assertEqual(Engine().url, "http://localhost:19002")
        self.assertEqual(
            Engine(endpoint="http://localhost:19003").url, "http://localhost:19003"
        )
