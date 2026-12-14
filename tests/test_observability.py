"""Unit tests for OpenTelemetry tracing, structured logging, and PII redaction."""

from __future__ import annotations

import pathlib
import tempfile
import unittest

from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

from automated_dungeon_master import (
    campaign_store,
    dm_agents,
    llm_factory,
    observability,
)


class ObservabilityTest(unittest.TestCase):

    def test_redact_pii_text_scrubs_common_pii_and_credentials(self):
        raw = (
            "Email alice.smith@example.org, call (415) 555-0199, SSN 123-45-6789, "
            "IP 192.168.1.42, Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9, "
            "key sk-synthetic1234567890abcd."
        )
        redacted = observability.redact_pii_text(raw)
        for forbidden in (
            "alice.smith@example.org",
            "415",
            "555-0199",
            "123-45-6789",
            "192.168.1.42",
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9",
            "sk-synthetic1234567890abcd",
        ):
            self.assertNotIn(forbidden, redacted)
        for marker in (
            "[REDACTED_EMAIL]",
            "[REDACTED_PHONE]",
            "[REDACTED_SSN]",
            "[REDACTED_IP]",
            "Bearer [REDACTED_TOKEN]",
            "[REDACTED_API_KEY]",
        ):
            self.assertIn(marker, redacted)

    def test_redact_pii_value_masks_sensitive_keys_but_preserves_npc_secret(self):
        payload = {
            "api_key": "plaintext-value",
            "authorization": "raw-header",
            "secret": "He hid the tavern key behind the barrel.",
            "nested": ["dm@example.org"],
        }
        cleaned = observability.redact_pii_value(payload)
        self.assertEqual("[REDACTED_SECRET]", cleaned["api_key"])
        self.assertEqual("[REDACTED_SECRET]", cleaned["authorization"])
        self.assertEqual(
            "He hid the tavern key behind the barrel.", cleaned["secret"]
        )
        self.assertEqual(["[REDACTED_EMAIL]"], cleaned["nested"])

    def test_otel_spans_and_redacted_trace_emitted_during_workflow(self):
        exporter = InMemorySpanExporter()
        provider = observability.configure_observability(
            span_exporter=exporter,
            use_simple_span_processor=True,
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            store = campaign_store.CampaignStore(pathlib.Path(tmp_dir))
            store.create_campaign(
                title="OTel Demo",
                premise="Reach out to player@example.org for session zero.",
            )
            demo_model = llm_factory.build_model(
                backend=llm_factory.ModelBackend.DEMO
            )
            result = dm_agents.run_campaign_bootstrap(
                store,
                demo_model,
                prompt="Bootstrap for player@example.org",
                tracer_provider=provider,
            )
            self.assertIsNotNone(result.trace_path)
            assert result.trace_path is not None
            trace_text = result.trace_path.read_text(encoding="utf-8")
            self.assertNotIn("player@example.org", trace_text)

        spans = exporter.get_finished_spans()
        span_names = [span.name for span in spans]
        self.assertIn("workflow.campaign_bootstrap_workflow", span_names)
        self.assertTrue(
            any(name.startswith("tool.call.") for name in span_names)
        )


if __name__ == "__main__":
    unittest.main()
