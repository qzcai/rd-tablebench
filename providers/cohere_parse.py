"""Azure ML Cohere Parse v5 provider for RD-TableBench."""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path
from threading import Lock
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

from providers.errors import ProviderRequestError

MODEL = "parse-v5.0"
PDF_DPI = 150
TOKEN_SCOPE = "https://ml.azure.com/.default"
RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 20

_TOKEN_LOCK = Lock()
_TOKEN_PROVIDERS: dict[str, Callable[[], str]] = {}


def _validate_endpoint(endpoint: str) -> str:
    url = urlsplit(endpoint)
    if (
        url.scheme != "https"
        or not url.hostname
        or url.username is not None
        or url.path != "/v2/parse"
        or url.query
        or url.fragment
    ):
        raise ValueError(
            "COHERE_API_ENDPOINT must be an HTTPS /v2/parse URL without "
            "credentials or parameters."
        )
    return endpoint


def _get_token(auth_mode: str) -> str:
    from azure.core.exceptions import AzureError
    from azure.identity import (
        AzureCliCredential,
        DefaultAzureCredential,
        get_bearer_token_provider,
    )

    if auth_mode not in {"default", "azure_cli"}:
        raise ValueError("COHERE_AUTH_MODE must be 'default' or 'azure_cli'.")

    with _TOKEN_LOCK:
        provider = _TOKEN_PROVIDERS.get(auth_mode)
        if provider is None:
            credential = (
                AzureCliCredential()
                if auth_mode == "azure_cli"
                else DefaultAzureCredential(exclude_managed_identity_credential=True)
            )
            provider = get_bearer_token_provider(credential, TOKEN_SCOPE)
            _TOKEN_PROVIDERS[auth_mode] = provider
        try:
            return provider()
        except AzureError as error:
            raise RuntimeError(
                "Cohere Entra authentication failed; check your Azure credentials."
            ) from error


def _retry_delay(response: httpx.Response | None, attempt: int) -> float:
    if response is not None:
        for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
            try:
                delay = float(response.headers.get(name, 0)) * scale
                if delay > 0:
                    return delay
            except (TypeError, ValueError):
                pass
    return min(2 ** (attempt + 1), 30)


def _render_pdf_pages(input_path: Path) -> list[bytes]:
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    import pymupdf

    zoom = PDF_DPI / 72.0
    matrix = pymupdf.Matrix(zoom, zoom)
    pages: list[bytes] = []
    with pymupdf.open(str(input_path)) as document:
        for page in document:
            pixmap = page.get_pixmap(matrix=matrix, alpha=False)
            pages.append(pixmap.tobytes("png"))
    if not pages:
        raise ValueError(f"PDF contains no pages: {input_path}")
    return pages


def _parse_page(
    endpoint: str,
    model_group: str,
    auth_mode: str,
    model: str,
    png_bytes: bytes,
    timeout_s: float,
) -> dict[str, Any]:
    encoded = base64.b64encode(png_bytes).decode("ascii")
    payload = {
        "model": model,
        "document": {
            "type": "image_url",
            "image_url": f"data:image/png;base64,{encoded}",
        },
        "output_format": "markdown",
    }
    response: httpx.Response | None = None
    for attempt in range(MAX_ATTEMPTS):
        token = _get_token(auth_mode)
        headers = {
            "Authorization": f"Bearer {token}",
            "azureml-model-group": model_group,
            "Content-Type": "application/json",
        }
        try:
            response = httpx.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=timeout_s,
            )
        except httpx.TransportError as error:
            if attempt == MAX_ATTEMPTS - 1:
                raise ProviderRequestError("Cohere Parse request failed.") from error
            time.sleep(_retry_delay(None, attempt))
            continue

        if response.status_code in RETRYABLE_STATUS_CODES:
            if attempt == MAX_ATTEMPTS - 1:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as error:
                    raise ProviderRequestError(
                        "Cohere Parse request failed."
                    ) from error
            time.sleep(_retry_delay(response, attempt))
            continue

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as error:
            raise ProviderRequestError("Cohere Parse request failed.") from error
        break

    assert response is not None
    try:
        body = response.json()
    except ValueError as error:
        raise ProviderRequestError(
            "Cohere Parse returned invalid JSON."
        ) from error
    if not isinstance(body, dict):
        raise TypeError("Cohere Parse returned a non-object response.")
    pages = body.get("pages")
    if not isinstance(pages, list) or len(pages) != 1 or not isinstance(pages[0], dict):
        raise ProviderRequestError(
            "Unexpected Cohere Parse response: expected one page."
        )
    markdown = pages[0].get("markdown")
    if not isinstance(markdown, dict) or not isinstance(markdown.get("content"), str):
        raise ProviderRequestError(
            "Unexpected Cohere Parse response: missing Markdown content."
        )
    return body


def analyze(input_path: Path, model: str = MODEL) -> dict[str, Any]:
    """Render one PDF to PNG pages, call Cohere /v2/parse, and return raw JSON."""
    endpoint_value = os.environ.get("COHERE_API_ENDPOINT", "").strip()
    model_group = os.environ.get("COHERE_MODEL_GROUP", "").strip()
    if not endpoint_value or not model_group:
        raise RuntimeError(
            "COHERE_API_ENDPOINT and COHERE_MODEL_GROUP are required."
        )
    endpoint = _validate_endpoint(endpoint_value)
    auth_mode = os.environ.get("COHERE_AUTH_MODE", "default").strip() or "default"
    if auth_mode not in {"default", "azure_cli"}:
        raise ValueError("COHERE_AUTH_MODE must be 'default' or 'azure_cli'.")
    timeout_s = float(os.environ.get("COHERE_TIMEOUT_S", "180"))

    page_images = _render_pdf_pages(input_path)
    responses = [
        _parse_page(
            endpoint=endpoint,
            model_group=model_group,
            auth_mode=auth_mode,
            model=model,
            png_bytes=png_bytes,
            timeout_s=timeout_s,
        )
        for png_bytes in page_images
    ]
    if len(responses) == 1:
        return responses[0]
    return {
        "model": model,
        "pages": [response["pages"][0] for response in responses],
    }
