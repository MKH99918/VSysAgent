"""Offline regression tests. No external requests or benchmark inputs."""
import contextlib
import importlib
import io
import os
import secrets
import unittest
from unittest.mock import Mock, patch

import utils


class IsolationTests(unittest.TestCase):
    def test_adapters(self):
        probe = """import unittest, os
class CheckEnvironment(unittest.TestCase):
    def test_no_credentials(self):
        for name in ("VSYS_API_KEY", "VSYS_BASE_URL", "OPENAI_API_KEY", "OTHER_SECRET"):
            self.assertNotIn(name, os.environ)
"""
        marker = secrets.token_hex(16)
        with patch.dict(os.environ, {name: marker for name in
                ("VSYS_API_KEY", "VSYS_BASE_URL", "OPENAI_API_KEY", "OTHER_SECRET")}):
            for name in ("run_classeval", "run_classeval_tdd", "run_classeval_pro"):
                with self.subTest(adapter=name):
                    status, detail = importlib.import_module(name).run_unittest("", probe)
                    self.assertEqual(status, "passed")
                    self.assertIn("Ran 1 test", detail)
                    self.assertNotIn(marker, detail)
            self.assertEqual(os.environ["VSYS_API_KEY"], marker)

    def test_provider_logs(self):
        marker = secrets.token_hex(20)
        client = Mock()
        call = client.chat.completions.create
        call.side_effect = RuntimeError(marker)
        output = io.StringIO()
        with patch.dict(os.environ, {"VSYS_API_KEY": marker}), contextlib.redirect_stdout(output):
            result = utils.generate_one_completion(client, [], utils.get_config(), "mock")
            self.assertNotIn(marker, result)
            call.side_effect = None
            call.return_value.choices = [Mock(message=Mock(content=marker), finish_reason="stop")]
            result = utils.generate_one_completion(client, [], utils.get_config(), "mock")
            self.assertEqual(result, "[REDACTED]")
        self.assertNotIn(marker, output.getvalue())

    def test_endpoint(self):
        with patch.object(utils, "OpenAI") as sdk, patch.dict(os.environ, {"VSYS_API_KEY": secrets.token_hex(16)}):
            for url in ("http://example.invalid", "https://user@example.invalid",
                        "https://example.invalid/?param=value"):
                os.environ["VSYS_BASE_URL"] = url
                with self.assertRaises(ValueError):
                    utils.get_client(None)
            sdk.assert_not_called()
            os.environ["VSYS_BASE_URL"] = "https://example.invalid/v1"
            utils.get_client(None)
            sdk.assert_called_once()


if __name__ == "__main__":
    unittest.main()
