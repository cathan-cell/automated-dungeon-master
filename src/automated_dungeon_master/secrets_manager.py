"""Secret management abstraction with Google Cloud Secret Manager integration.

Supports:
- Dedicated Google Cloud Secret Manager lookup via ``google-cloud-secret-manager``
  (when ``SECRET_MANAGER_PROJECT`` / ``GOOGLE_CLOUD_PROJECT`` and a secret ID
  are configured).
- Environment-variable fallback for local development and CI.
- In-memory TTL caching so secrets are never written to disk or logged.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Protocol

logger = logging.getLogger(__name__)

_DEFAULT_CACHE_TTL_SECONDS = 300.0


class SecretProvider(Protocol):
    """Protocol for retrieving named secrets without hardcoding credentials."""

    def get_secret(self, secret_id: str, *, version: str = "latest") -> str:
        """Fetches the secret value for ``secret_id``.

        Args:
            secret_id: Logical secret identifier or environment variable name.
            version: Secret version selector (defaults to ``"latest"``).

        Returns:
            Non-empty secret string.

        Raises:
            RuntimeError: If the secret cannot be resolved.
        """


class EnvSecretProvider:
    """Resolves secrets from process environment variables for local dev."""

    def get_secret(self, secret_id: str, *, version: str = "latest") -> str:
        """Reads ``secret_id`` from ``os.environ``."""
        del version
        value = os.environ.get(secret_id, "").strip()
        if not value:
            raise RuntimeError(
                f"Environment variable {secret_id!r} is not set."
            )
        return value


class GcpSecretManagerProvider:
    """Fetches secrets from Google Cloud Secret Manager with TTL caching.

    Uses ``google.cloud.secretmanager.SecretManagerServiceClient`` (available
    via the ``[gcp]`` optional extra) or an injected client for testing.
    """

    def __init__(
        self,
        project_id: str,
        *,
        client: Any | None = None,
        cache_ttl_seconds: float = _DEFAULT_CACHE_TTL_SECONDS,
    ):
        """Initializes the Secret Manager provider for ``project_id``.

        Args:
            project_id: Google Cloud project ID hosting the secrets.
            client: Optional pre-built ``SecretManagerServiceClient`` (used for
                dependency injection and unit testing).
            cache_ttl_seconds: Duration to cache resolved secret payloads in
                memory before re-fetching.

        Raises:
            ValueError: If ``project_id`` is empty.
        """
        cleaned_project = project_id.strip()
        if not cleaned_project:
            raise ValueError("project_id must not be empty.")
        self._project_id = cleaned_project
        self._client = client
        self._cache_ttl = max(0.0, cache_ttl_seconds)
        self._cache: dict[tuple[str, str], tuple[float, str]] = {}

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        try:
            from google.cloud import secretmanager  # type: ignore[import-not-found]
        except ImportError as err:
            raise RuntimeError(
                "google-cloud-secret-manager is required for Secret Manager "
                'access. Install with `pip install "automated-dungeon-master[gcp]"`.'
            ) from err
        self._client = secretmanager.SecretManagerServiceClient()
        return self._client

    def get_secret(self, secret_id: str, *, version: str = "latest") -> str:
        """Retrieves ``projects/{project}/secrets/{secret_id}/versions/{version}``."""
        key = (secret_id.strip(), version.strip() or "latest")
        if not key[0]:
            raise ValueError("secret_id must not be empty.")

        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None and (now - cached[0]) < self._cache_ttl:
            return cached[1]

        resource_name = (
            f"projects/{self._project_id}/secrets/{key[0]}/versions/{key[1]}"
        )
        logger.info("Fetching secret %r from Secret Manager", resource_name)
        response = self._get_client().access_secret_version(
            request={"name": resource_name}
        )
        secret_value = response.payload.data.decode("utf-8").strip()
        if not secret_value:
            raise RuntimeError(
                f"Secret {resource_name!r} resolved to an empty value."
            )
        self._cache[key] = (now, secret_value)
        return secret_value


def resolve_gemini_api_key(
    *,
    secret_provider: SecretProvider | None = None,
    secret_id: str = "",
    project_id: str = "",
) -> str:
    """Resolves a Gemini API key from Secret Manager or ``GOOGLE_API_KEY``.

    Resolution order:
    1. Explicit ``secret_provider`` if supplied.
    2. Google Cloud Secret Manager when ``GEMINI_API_KEY_SECRET_ID`` (or
       ``secret_id``) and ``SECRET_MANAGER_PROJECT`` / ``GOOGLE_CLOUD_PROJECT``
       (or ``project_id``) are configured.
    3. Local environment variable ``GOOGLE_API_KEY``.

    Args:
        secret_provider: Optional custom ``SecretProvider`` implementation.
        secret_id: Optional Secret Manager secret ID override.
        project_id: Optional GCP project ID override.

    Returns:
        Resolved non-empty API key string (never logged).

    Raises:
        RuntimeError: If no API key can be resolved from Secret Manager or env.
    """
    target_secret = (
        secret_id.strip()
        or os.environ.get("GEMINI_API_KEY_SECRET_ID", "").strip()
    )
    target_project = (
        project_id.strip()
        or os.environ.get("SECRET_MANAGER_PROJECT", "").strip()
        or os.environ.get("GOOGLE_CLOUD_PROJECT", "").strip()
    )

    if secret_provider is not None:
        return secret_provider.get_secret(target_secret or "GOOGLE_API_KEY")

    if target_secret and target_project:
        provider = GcpSecretManagerProvider(project_id=target_project)
        return provider.get_secret(target_secret)

    try:
        return EnvSecretProvider().get_secret("GOOGLE_API_KEY")
    except RuntimeError as err:
        raise RuntimeError(
            "GOOGLE_API_KEY must be set (or configure GEMINI_API_KEY_SECRET_ID "
            "and SECRET_MANAGER_PROJECT for Google Cloud Secret Manager) when "
            "using --backend gemini_api. Use --backend demo to run offline "
            "without credentials."
        ) from err
