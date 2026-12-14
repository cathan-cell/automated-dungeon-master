"""Unit tests for Secret Manager provider and LLM credential resolution."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from automated_dungeon_master import llm_factory, secrets_manager


class _FakeSecretManagerClient:
    """In-memory stand-in for google.cloud.secretmanager.SecretManagerServiceClient."""

    def __init__(self, secrets: dict[str, str]):
        self._secrets = secrets
        self.calls: list[str] = []

    def access_secret_version(self, request: dict[str, str]) -> SimpleNamespace:
        name = request["name"]
        self.calls.append(name)
        val = self._secrets[name]
        return SimpleNamespace(payload=SimpleNamespace(data=val.encode("utf-8")))


class SecretsManagerTest(unittest.TestCase):

    def test_gcp_secret_manager_provider_fetches_and_caches(self):
        resource = (
            "projects/demo-project/secrets/dm-api-key/versions/latest"
        )
        fake_client = _FakeSecretManagerClient(
            {resource: "synthetic-secret-value\n"}
        )
        provider = secrets_manager.GcpSecretManagerProvider(
            project_id="demo-project",
            client=fake_client,
            cache_ttl_seconds=60.0,
        )
        first = provider.get_secret("dm-api-key")
        second = provider.get_secret("dm-api-key")
        self.assertEqual("synthetic-secret-value", first)
        self.assertEqual("synthetic-secret-value", second)
        self.assertEqual([resource], fake_client.calls)

    def test_resolve_gemini_api_key_with_injected_secret_provider(self):
        resource = (
            "projects/demo-project/secrets/dm-api-key/versions/latest"
        )
        fake_client = _FakeSecretManagerClient({resource: "from-sm-key"})
        provider = secrets_manager.GcpSecretManagerProvider(
            project_id="demo-project", client=fake_client
        )
        with mock.patch.dict(
            os.environ, {"GEMINI_API_KEY_SECRET_ID": "dm-api-key"}, clear=True
        ):
            model = llm_factory.build_model(
                model_name="gemini-2.5-flash",
                backend=llm_factory.ModelBackend.GEMINI_API,
                secret_provider=provider,
            )
            self.assertEqual("gemini-2.5-flash", model)
            self.assertEqual("from-sm-key", os.environ["GOOGLE_API_KEY"])

    def test_resolve_gemini_api_key_missing_raises_actionable_error(self):
        with (
            mock.patch.dict(os.environ, {}, clear=True),
            self.assertRaisesRegex(
                RuntimeError, "GEMINI_API_KEY_SECRET_ID"
            ),
        ):
            secrets_manager.resolve_gemini_api_key()


if __name__ == "__main__":
    unittest.main()
