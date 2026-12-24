from __future__ import annotations

import base64
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import httpx

UPSTREAM_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UPSTREAM_ROOT))

from providers import cohere_parse  # noqa: E402
from providers.errors import ProviderRequestError  # noqa: E402


class CohereParseTests(unittest.TestCase):
    def setUp(self) -> None:
        cohere_parse._TOKEN_PROVIDERS.clear()

    def tearDown(self) -> None:
        cohere_parse._TOKEN_PROVIDERS.clear()

    @staticmethod
    def _environment(**overrides: str) -> dict[str, str]:
        env = {
            "COHERE_API_ENDPOINT": "https://example.inference.ml.azure.com/v2/parse",
            "COHERE_MODEL_GROUP": "test-group",
        }
        env.update(overrides)
        return env

    @staticmethod
    def _azure_modules(
        default_cred: Mock | None = None,
        cli_cred: Mock | None = None,
        token_value: str = "entra-token",
    ) -> dict[str, types.ModuleType]:
        azure = types.ModuleType("azure")
        azure.__path__ = []
        core = types.ModuleType("azure.core")
        core.__path__ = []
        exceptions = types.ModuleType("azure.core.exceptions")

        class FakeAzureError(Exception):
            pass

        setattr(exceptions, "AzureError", FakeAzureError)
        identity = types.ModuleType("azure.identity")
        setattr(identity, "DefaultAzureCredential", default_cred or Mock())
        setattr(identity, "AzureCliCredential", cli_cred or Mock())
        setattr(
            identity,
            "get_bearer_token_provider",
            Mock(return_value=Mock(return_value=token_value)),
        )
        return {
            "azure": azure,
            "azure.core": core,
            "azure.core.exceptions": exceptions,
            "azure.identity": identity,
        }

    def test_analyze_renders_pdf_uses_entra_without_mi_and_returns_raw_response(self):
        raw = {
            "pages": [
                {
                    "markdown": {
                        "content": "<table><tr><td>A</td></tr></table>",
                    }
                }
            ]
        }
        default_cred = Mock()
        response = httpx.Response(
            200,
            json=raw,
            request=httpx.Request(
                "POST",
                "https://example.inference.ml.azure.com/v2/parse",
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "case.pdf"
            pdf.write_bytes(b"%PDF-1.4")
            with (
                patch.dict(os.environ, self._environment(), clear=True),
                patch.dict(sys.modules, self._azure_modules(default_cred=default_cred)),
                patch.object(
                    cohere_parse,
                    "_render_pdf_pages",
                    return_value=[b"png-bytes"],
                ) as render,
                patch("providers.cohere_parse.httpx.post", return_value=response) as post,
            ):
                actual = cohere_parse.analyze(pdf)

        self.assertEqual(actual, raw)
        render.assert_called_once_with(pdf)
        default_cred.assert_called_once_with(exclude_managed_identity_credential=True)
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer entra-token")
        self.assertEqual(kwargs["headers"]["azureml-model-group"], "test-group")
        self.assertEqual(kwargs["json"]["model"], "parse-v5.0")
        self.assertEqual(kwargs["json"]["output_format"], "markdown")
        encoded = kwargs["json"]["document"]["image_url"].split(",", 1)[1]
        self.assertEqual(base64.b64decode(encoded), b"png-bytes")

    def test_analyze_supports_azure_cli_auth_and_multipage_pdf(self):
        cli_cred = Mock()
        req = httpx.Request("POST", "https://example.inference.ml.azure.com/v2/parse")
        responses = [
            httpx.Response(
                200,
                json={"pages": [{"markdown": {"content": "<table><tr><td>1</td></tr></table>"}}]},
                request=req,
            ),
            httpx.Response(
                200,
                json={"pages": [{"markdown": {"content": "<table><tr><td>2</td><td>3</td></tr></table>"}}]},
                request=req,
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "case.pdf"
            pdf.write_bytes(b"%PDF-1.4")
            with (
                patch.dict(
                    os.environ,
                    self._environment(COHERE_AUTH_MODE="azure_cli"),
                    clear=True,
                ),
                patch.dict(sys.modules, self._azure_modules(cli_cred=cli_cred)),
                patch.object(
                    cohere_parse,
                    "_render_pdf_pages",
                    return_value=[b"page1", b"page2"],
                ),
                patch("providers.cohere_parse.httpx.post", side_effect=responses),
            ):
                actual = cohere_parse.analyze(pdf)

        cli_cred.assert_called_once_with()
        self.assertEqual(len(actual["pages"]), 2)
        self.assertIn("<td>2</td>", actual["pages"][1]["markdown"]["content"])

    def test_analyze_retries_with_retry_after_header(self):
        req = httpx.Request("POST", "https://example.inference.ml.azure.com/v2/parse")
        rate_limited = httpx.Response(
            429,
            headers={"retry-after": "3"},
            request=req,
        )
        ok = httpx.Response(
            200,
            json={"pages": [{"markdown": {"content": "<table><tr><td>A</td></tr></table>"}}]},
            request=req,
        )
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "case.pdf"
            pdf.write_bytes(b"%PDF-1.4")
            with (
                patch.dict(os.environ, self._environment(), clear=True),
                patch.dict(sys.modules, self._azure_modules()),
                patch.object(cohere_parse, "_render_pdf_pages", return_value=[b"png"]),
                patch("providers.cohere_parse.httpx.post", side_effect=[rate_limited, ok]) as post,
                patch("providers.cohere_parse.time.sleep") as sleep,
            ):
                cohere_parse.analyze(pdf)

        self.assertEqual(post.call_count, 2)
        sleep.assert_called_once_with(3.0)

    def test_analyze_validates_required_env_and_endpoint_shape(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                RuntimeError,
                "COHERE_API_ENDPOINT.*COHERE_MODEL_GROUP",
            ):
                cohere_parse.analyze(Path("case.pdf"))

        with patch.dict(
            os.environ,
            self._environment(COHERE_API_ENDPOINT="http://insecure.test/v2/parse"),
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "HTTPS /v2/parse"):
                cohere_parse.analyze(Path("case.pdf"))

        with patch.dict(
            os.environ,
            self._environment(COHERE_AUTH_MODE="api_key"),
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "COHERE_AUTH_MODE"):
                cohere_parse.analyze(Path("case.pdf"))

    def test_analyze_wraps_http_failure_as_provider_request_error(self):
        req = httpx.Request("POST", "https://example.inference.ml.azure.com/v2/parse")
        bad = httpx.Response(400, text="bad request", request=req)
        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "case.pdf"
            pdf.write_bytes(b"%PDF-1.4")
            with (
                patch.dict(os.environ, self._environment(), clear=True),
                patch.dict(sys.modules, self._azure_modules()),
                patch.object(cohere_parse, "_render_pdf_pages", return_value=[b"png"]),
                patch("providers.cohere_parse.httpx.post", return_value=bad),
            ):
                with self.assertRaisesRegex(
                    ProviderRequestError,
                    "Cohere Parse request failed",
                ):
                    cohere_parse.analyze(pdf)

    def test_analyze_does_not_wrap_missing_local_pdf(self):
        with (
            patch.dict(os.environ, self._environment(), clear=True),
            patch("providers.cohere_parse.httpx.post") as post,
        ):
            with self.assertRaises(FileNotFoundError):
                cohere_parse.analyze(Path("missing.pdf"))
        post.assert_not_called()

    def test_render_pdf_pages_rasterizes_pdf_to_png(self):
        import pymupdf

        with tempfile.TemporaryDirectory() as directory:
            pdf = Path(directory) / "sample.pdf"
            doc = pymupdf.open()
            page = doc.new_page(width=200, height=100)
            page.insert_text((20, 40), "Table cell")
            doc.save(str(pdf))
            doc.close()

            pages = cohere_parse._render_pdf_pages(pdf)

        self.assertEqual(len(pages), 1)
        self.assertTrue(pages[0].startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()
