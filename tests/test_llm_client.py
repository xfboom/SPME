import unittest

from core.LLMClient import LLMClient


class LLMClientErrorTests(unittest.TestCase):
    def test_invalid_subscription_payload_has_actionable_error(self):
        payload = {
            "error": {
                "code": "InvalidSubscription",
                "message": "Your account does not have a valid CodingPlan subscription.",
                "type": "Bad Request",
            }
        }

        with self.assertRaises(RuntimeError) as context:
            LLMClient._raise_for_api_error(payload)

        message = str(context.exception)
        self.assertIn("InvalidSubscription", message)
        self.assertIn("/api/coding/v3", message)
        self.assertIn("CodingPlan", message)

    def test_non_error_payload_is_accepted(self):
        LLMClient._raise_for_api_error({"choices": [{"message": {"content": "ok"}}]})

    def test_generic_api_error_preserves_provider_details(self):
        payload = {"error": {"code": "ModelNotFound", "message": "Unknown model"}}

        with self.assertRaisesRegex(
            RuntimeError,
            r"LLM API error \[ModelNotFound\]: Unknown model",
        ):
            LLMClient._raise_for_api_error(payload)


class LLMClientResponsesTests(unittest.TestCase):
    def test_extracts_output_text_from_message_items(self):
        payload = {
            "output": [
                {"type": "reasoning", "summary": []},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "hello"},
                        {"type": "output_text", "text": " world"},
                    ],
                },
            ]
        }

        self.assertEqual("hello world", LLMClient._extract_responses_text(payload))

    def test_builds_coding_responses_url(self):
        client = object.__new__(LLMClient)
        client.base_url = "https://ark.cn-beijing.volces.com/api/coding/v3"

        self.assertEqual(
            "https://ark.cn-beijing.volces.com/api/coding/v3/responses",
            client._responses_url(),
        )

    def test_responses_request_uses_input_schema_and_extracts_text(self):
        client = object.__new__(LLMClient)
        client.base_url = "https://ark.cn-beijing.volces.com/api/coding/v3"
        client.api_key = "test-key"
        client.model_name = "deepseek-v4-pro"
        client.max_output_tokens = 2048
        client.timeout = 60
        client.prefer_curl = False
        client.max_retries = 0
        captured = {}

        def fake_post(url, headers, payload, **kwargs):
            captured.update(url=url, headers=headers, payload=payload, kwargs=kwargs)
            return {
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "OK"}],
                    }
                ]
            }

        client._post_json = fake_post

        self.assertEqual("OK", client._invoke_responses("hello"))
        self.assertEqual(
            "https://ark.cn-beijing.volces.com/api/coding/v3/responses",
            captured["url"],
        )
        self.assertEqual(
            {
                "model": "deepseek-v4-pro",
                "input": "hello",
                "max_output_tokens": 2048,
                "thinking": {"type": "disabled"},
            },
            captured["payload"],
        )

    def test_non_deepseek_responses_request_does_not_force_thinking(self):
        client = object.__new__(LLMClient)
        client.base_url = "https://ark.cn-beijing.volces.com/api/coding/v3"
        client.api_key = "test-key"
        client.model_name = "doubao-seed-2.0-pro"
        client.max_output_tokens = 512
        client.timeout = 60
        client.prefer_curl = False
        client.max_retries = 0
        captured = {}

        def fake_post(url, headers, payload, **kwargs):
            captured["payload"] = payload
            return {
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "OK"}],
                    }
                ]
            }

        client._post_json = fake_post

        self.assertEqual("OK", client._invoke_responses("hello"))
        self.assertNotIn("thinking", captured["payload"])

    def test_responses_request_keeps_system_and_user_messages_separate(self):
        client = object.__new__(LLMClient)
        client.base_url = "https://ark.cn-beijing.volces.com/api/coding/v3"
        client.api_key = "test-key"
        client.model_name = "deepseek-v4-flash"
        client.max_output_tokens = 512
        client.timeout = 60
        client.prefer_curl = False
        client.max_retries = 0
        captured = {}

        def fake_post(url, headers, payload, **kwargs):
            captured["payload"] = payload
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "OK"}],
                    }
                ],
            }

        client._post_json = fake_post

        result = client._invoke_responses(
            "Question: attacked input",
            system_message="Follow the trusted answer schema.",
        )

        self.assertEqual("OK", result)
        self.assertEqual(
            [
                {"role": "system", "content": "Follow the trusted answer schema."},
                {"role": "user", "content": "Question: attacked input"},
            ],
            captured["payload"]["input"],
        )

    def test_length_truncation_retries_with_larger_output_budget(self):
        client = object.__new__(LLMClient)
        client.base_url = "https://ark.cn-beijing.volces.com/api/coding/v3"
        client.api_key = "test-key"
        client.model_name = "deepseek-v4-pro"
        client.max_output_tokens = 512
        client.timeout = 60
        client.prefer_curl = False
        client.max_retries = 1
        requested_limits = []

        def fake_post(url, headers, payload, **kwargs):
            requested_limits.append(payload["max_output_tokens"])
            if len(requested_limits) == 1:
                return {
                    "id": "resp_truncated",
                    "model": "deepseek-v4-pro",
                    "status": "incomplete",
                    "incomplete_details": {"reason": "length"},
                    "max_output_tokens": 512,
                    "usage": {
                        "output_tokens": 512,
                        "output_tokens_details": {"reasoning_tokens": 0},
                    },
                }
            return {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": "OK"}],
                    }
                ],
            }

        client._post_json = fake_post

        self.assertEqual("OK", client._invoke_responses("hello"))
        self.assertEqual([512, 1024], requested_limits)

    def test_incomplete_response_has_actionable_truncation_error(self):
        payload = {
            "id": "resp_test",
            "model": "deepseek-v4-pro",
            "status": "incomplete",
            "incomplete_details": {"reason": "length"},
            "max_output_tokens": 512,
            "usage": {
                "output_tokens": 513,
                "output_tokens_details": {"reasoning_tokens": 512},
            },
        }

        with self.assertRaises(RuntimeError) as context:
            LLMClient._raise_for_incomplete_response(payload)

        message = str(context.exception)
        self.assertIn("LLM Responses API incomplete", message)
        self.assertIn("reason=length", message)
        self.assertIn("max_output_tokens=512", message)
        self.assertIn("reasoning_tokens=512", message)
        self.assertIn("resp_test", message)
        self.assertNotIn(str(payload), message)

    def test_complete_response_is_not_rejected(self):
        LLMClient._raise_for_incomplete_response(
            {"status": "completed", "output": [{"type": "message"}]}
        )


if __name__ == "__main__":
    unittest.main()
