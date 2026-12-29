import unittest
from concurrent.futures import TimeoutError as FutureTimeoutError
from unittest.mock import MagicMock, patch

from phase4.crew_orchestrator import (
    build_agent_sections,
    build_final_report,
    build_verified_facts,
    extract_features,
    extract_incident_timestamp,
    extract_metrics_summary,
    process_agent_outputs,
    validate_agent_payload,
    validate_mcp_response,
    fetch_mcp_evidence,
    extract_raw_task_outputs,
    run_crew_safely,
)


class AgentOutputValidationTests(unittest.TestCase):
    def test_accepts_valid_anomaly_payload(self):
        payload = validate_agent_payload(
            "anomaly",
            '{"checks":["obtain_feature_mapping","obtain_machine_baseline"]}',
        )
        self.assertEqual(
            payload["checks"],
            ["obtain_feature_mapping", "obtain_machine_baseline"],
        )

    def test_accepts_json_inside_markdown_fence(self):
        payload = validate_agent_payload(
            "evidence",
            '```json\n{"sources":["application_logs"]}\n```',
        )
        self.assertEqual(payload["sources"], ["application_logs"])

    def test_rejects_unknown_anomaly_identifier(self):
        with self.assertRaises(ValueError):
            validate_agent_payload("anomaly", '{"checks":["cpu_is_abnormal"]}')

    def test_rejects_free_form_extra_claim(self):
        with self.assertRaises(ValueError):
            validate_agent_payload(
                "anomaly",
                '{"checks":["obtain_feature_mapping"],'
                '"finding":"features prove CPU failure"}',
            )

    def test_rejects_causal_rca_decision(self):
        with self.assertRaises(ValueError):
            validate_agent_payload(
                "rca",
                '{"decision":"database_failure",'
                '"evidence_required":["application_logs"]}',
            )

    def test_rejects_unavailable_evidence_identifier(self):
        with self.assertRaises(ValueError):
            validate_agent_payload(
                "evidence",
                '{"sources":["pagerduty_alerts_confirmed"]}',
            )

    def test_rejects_duplicate_identifiers(self):
        with self.assertRaises(ValueError):
            validate_agent_payload(
                "remediation",
                '{"actions":["collect_missing_evidence",'
                '"collect_missing_evidence"]}',
            )

    def test_rejects_non_list_values(self):
        with self.assertRaises(ValueError):
            validate_agent_payload("anomaly", '{"checks":"obtain_feature_mapping"}')

    def test_rejects_unknown_role(self):
        with self.assertRaises(ValueError):
            validate_agent_payload("unknown", "{}")

    def test_invalid_agent_output_uses_fallback(self):
        raw_outputs = [
            '{"checks":["invented_check"]}',
            '{"decision":"undetermined","evidence_required":["system_logs"]}',
            '{"sources":["application_logs"]}',
            '{"actions":["close_incident_now"]}',
        ]
        payloads, validation = process_agent_outputs(raw_outputs)

        self.assertIn("fallback_used", validation["anomaly"])
        self.assertIn("fallback_used", validation["remediation"])
        self.assertEqual(payloads["rca"]["decision"], "undetermined")
        self.assertEqual(payloads["evidence"]["sources"], ["application_logs"])

    def test_missing_agent_response_uses_fallback_for_that_role(self):
        payloads, validation = process_agent_outputs([
            '{"checks":["obtain_feature_mapping"]}',
            '{"decision":"undetermined","evidence_required":["application_logs"]}',
        ])
        self.assertIn("fallback_used", validation["evidence"])
        self.assertIn("fallback_used", validation["remediation"])
        self.assertIn("evidence", payloads)
        self.assertIn("remediation", payloads)


class EvidenceExtractionTests(unittest.TestCase):
    def setUp(self):
        self.incident_data = {
            "success": True,
            "incident": {
                "incident_db_id": 81,
                "incident_id": "SMD-machine-1-1-TEST",
                "severity": "low",
                "status": "open",
                "anomaly_score": 0.263,
                "machine_id": "machine-1-1",
                "created_at": "2026-12-28T15:40:48.535944+00:00",
                "resolution_notes": None,
                "resolved_at": None,
            },
        }
        self.features_data = {
            "success": True,
            "feature_count": 3,
            "features": [
                {"feature_index": 0, "feature_value": 0.25},
                {"feature_index": 1, "feature_value": 0.5},
                {"feature_index": 2, "feature_value": 0.75},
            ],
        }
        self.metrics_data = {
            "success": True,
            "evidence_status": "no_metrics_in_requested_window",
            "requested_time_window": {
                "start": "2026-12-28T15:25:48+00:00",
                "end": "2026-12-28T15:45:48+00:00",
                "before_minutes": 15,
                "after_minutes": 5,
            },
            "metric_scope": {
                "scope": "system_wide_unattributed",
                "machine_specific": False,
                "machine_id_filter_applied": False,
            },
            "observation_summary": {
                "total_observations": 0,
                "before_incident": 0,
                "after_incident": 0,
            },
            "metrics": [],
        }

    def test_extracts_only_valid_numerical_feature_records(self):
        raw = {
            "features": [
                {"feature_index": 0, "feature_value": 0.5},
                {"feature_index": "1", "feature_value": 0.4},
                {"feature_index": 2, "feature_value": "0.3"},
                {"feature_index": 3},
                None,
            ]
        }
        result = extract_features(raw)
        self.assertEqual(result, [{"feature_index": 0, "feature_value": 0.5}])

    def test_extracts_incident_timestamp_as_utc(self):
        parsed = extract_incident_timestamp(self.incident_data)
        self.assertEqual(parsed.isoformat(), "2026-12-28T15:40:48.535944+00:00")

    def test_builds_verified_facts_from_mcp_responses(self):
        facts = build_verified_facts(
            81, self.incident_data, self.features_data, self.metrics_data
        )
        self.assertEqual(facts["incident_id"], "SMD-machine-1-1-TEST")
        self.assertEqual(facts["feature_count_reported"], 3)
        self.assertEqual(facts["feature_count_validated"], 3)
        self.assertEqual(facts["root_cause"], "undetermined")
        self.assertEqual(
            facts["metrics"]["scope"], "system_wide_unattributed"
        )
        self.assertFalse(facts["metrics"]["machine_specific"])
        self.assertEqual(facts["metrics"]["total_observations"], 0)

    def test_metric_summary_preserves_no_observation_and_scope(self):
        summary = extract_metrics_summary(self.metrics_data)
        self.assertEqual(
            summary["evidence_status"], "no_metrics_in_requested_window"
        )
        self.assertEqual(summary["metrics_returned"], 0)
        self.assertEqual(summary["scope"], "system_wide_unattributed")
        self.assertFalse(summary["machine_id_filter_applied"])

    def test_missing_metrics_are_not_reported_as_normal(self):
        no_metrics = {
            **self.metrics_data,
            "metrics": [],
            "observation_summary": {
                "total_observations": 0,
                "before_incident": 0,
                "after_incident": 0,
            },
        }
        summary = extract_metrics_summary(no_metrics)
        self.assertEqual(summary["total_observations"], 0)
        self.assertEqual(summary["evidence_status"], "no_metrics_in_requested_window")


class ReportGenerationTests(EvidenceExtractionTests):
    def test_final_report_contains_all_four_specialist_sections(self):
        facts = build_verified_facts(
            81, self.incident_data, self.features_data, self.metrics_data
        )
        payloads, validation = process_agent_outputs([
            '{"checks":["obtain_feature_mapping"]}',
            '{"decision":"undetermined","evidence_required":["application_logs"]}',
            '{"sources":["application_logs"]}',
            '{"actions":["collect_missing_evidence"]}',
        ])
        report = build_final_report(
            facts,
            self.incident_data,
            self.features_data,
            self.metrics_data,
            build_agent_sections(payloads),
            validation,
        )
        for heading in (
            "Anomaly Detection Analyst",
            "RCA Engineer",
            "Production Evidence Analyst",
            "SRE Remediation Advisor",
        ):
            self.assertIn(heading, report)
        self.assertIn("Root cause undetermined: insufficient evidence.", report)
        self.assertIn("system_wide_unattributed", report)
        self.assertIn("validated count: 3", report)
        self.assertNotIn("The 30 stored feature values", report)

    def test_invalid_agent_outputs_do_not_break_report_generation(self):
        facts = build_verified_facts(
            81, self.incident_data, self.features_data, self.metrics_data
        )
        payloads, validation = process_agent_outputs([])
        sections = build_agent_sections(payloads)
        report = build_final_report(
            facts,
            self.incident_data,
            self.features_data,
            self.metrics_data,
            sections,
            validation,
        )
        self.assertIn("fallback_used", report)
        self.assertIn("SRE Remediation Advisor", report)


class MCPFailureHandlingTests(unittest.TestCase):
    def test_rejects_non_dictionary_mcp_response(self):
        with self.assertRaisesRegex(RuntimeError, "malformed data"):
            validate_mcp_response("get_incident_details", ["not", "a", "dict"])

    def test_rejects_mcp_response_with_success_false(self):
        with self.assertRaisesRegex(RuntimeError, "reported failure"):
            validate_mcp_response(
                "get_incident_details",
                {"success": False, "error": "Incident not found"},
            )

    def test_accepts_successful_mcp_response(self):
        response = {"success": True, "incident": {"incident_id": "INC-1"}}
        self.assertIs(
            validate_mcp_response("get_incident_details", response),
            response,
        )

    @patch("phase4.crew_orchestrator.asyncio.run_coroutine_threadsafe")
    @patch("phase4.crew_orchestrator.get_mcp_event_loop", return_value="loop")
    @patch("phase4.crew_orchestrator.call_mcp_tool", new_callable=MagicMock, return_value="coroutine-placeholder")
    def test_fetch_mcp_evidence_returns_validated_response(
        self, _call_tool, _get_loop, run_coroutine
    ):
        future = MagicMock()
        future.result.return_value = {"success": True, "value": 42}
        run_coroutine.return_value = future

        result = fetch_mcp_evidence(
            "get_incident_details", {"incident_db_id": 81}
        )
        self.assertEqual(result, {"success": True, "value": 42})
        future.result.assert_called_once()

    @patch("phase4.crew_orchestrator.asyncio.run_coroutine_threadsafe")
    @patch("phase4.crew_orchestrator.get_mcp_event_loop", return_value="loop")
    @patch("phase4.crew_orchestrator.call_mcp_tool", new_callable=MagicMock, return_value="coroutine-placeholder")
    def test_fetch_mcp_evidence_cancels_timed_out_request(
        self, _call_tool, _get_loop, run_coroutine
    ):
        future = MagicMock()
        future.result.side_effect = FutureTimeoutError()
        run_coroutine.return_value = future

        with self.assertRaisesRegex(TimeoutError, "timed out"):
            fetch_mcp_evidence(
                "get_incident_details",
                {"incident_db_id": 81},
                timeout_seconds=1,
            )
        future.cancel.assert_called_once()

    @patch("phase4.crew_orchestrator.asyncio.run_coroutine_threadsafe")
    @patch("phase4.crew_orchestrator.get_mcp_event_loop", return_value="loop")
    @patch("phase4.crew_orchestrator.call_mcp_tool", new_callable=MagicMock, return_value="coroutine-placeholder")
    def test_fetch_mcp_evidence_propagates_connection_error(
        self, _call_tool, _get_loop, run_coroutine
    ):
        future = MagicMock()
        future.result.side_effect = ConnectionError("MCP server disconnected")
        run_coroutine.return_value = future

        with self.assertRaisesRegex(ConnectionError, "disconnected"):
            fetch_mcp_evidence(
                "get_incident_details", {"incident_db_id": 81}
            )

    def test_extracts_four_agent_outputs(self):
        result = MagicMock()
        result.tasks_output = [
            MagicMock(raw='{"checks":["obtain_feature_mapping"]}'),
            MagicMock(raw='{"decision":"undetermined"}'),
        ]
        outputs = extract_raw_task_outputs(result)
        self.assertEqual(len(outputs), 4)
        self.assertEqual(outputs[0], '{"checks":["obtain_feature_mapping"]}')
        self.assertEqual(outputs[2], "")
        self.assertEqual(outputs[3], "")

    def test_missing_task_outputs_are_empty(self):
        self.assertEqual(extract_raw_task_outputs(None), ["", "", "", ""])

    def test_crew_exception_becomes_four_safe_fallback_outputs(self):
        crew = MagicMock()
        crew.kickoff.side_effect = RuntimeError("agent execution failed")

        outputs, error_name = run_crew_safely(crew)

        self.assertEqual(outputs, ["", "", "", ""])
        self.assertEqual(error_name, "RuntimeError")

    def test_crew_success_returns_task_outputs_without_error(self):
        crew = MagicMock()
        crew.kickoff.return_value = MagicMock(
            tasks_output=[
                MagicMock(raw='{"checks":["obtain_feature_mapping"]}'),
                MagicMock(raw='{"decision":"undetermined"}'),
                MagicMock(raw='{"sources":["application_logs"]}'),
                MagicMock(raw='{"actions":["collect_missing_evidence"]}'),
            ]
        )

        outputs, error_name = run_crew_safely(crew)

        self.assertEqual(len(outputs), 4)
        self.assertIsNone(error_name)



if __name__ == "__main__":
    unittest.main()
