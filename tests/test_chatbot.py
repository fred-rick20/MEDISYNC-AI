import os
import unittest
from unittest.mock import MagicMock, patch
import requests

import chatbot as chatbot_module
from chatbot import (
    FALLBACK_GENERAL_MESSAGE,
    FALLBACK_UNAVAILABLE_MESSAGE,
    HF_ROUTER_URL,
    HealthChatbot,
)


class TestHealthChatbot(unittest.TestCase):
    def setUp(self):
        self.bot = HealthChatbot()

    @patch.dict(os.environ, {"HF_API_KEY": "test-dummy-key", "HF_MODEL": "meta-llama/Llama-3.1-8B-Instruct"}, clear=False)
    @patch("chatbot.requests.post")
    def test_normal_openai_style_response(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "id": "chatcmpl-test",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "  Malaria is an illness spread by mosquitoes. Please consult a doctor.  ",
                    },
                }
            ],
        }
        mock_post.return_value = mock_resp

        reply = self.bot.get_response("What is malaria?")

        self.assertEqual(reply, "Malaria is an illness spread by mosquitoes. Please consult a doctor.")
        mock_post.assert_called_once()
        called_url = mock_post.call_args.args[0]
        called_kwargs = mock_post.call_args.kwargs
        self.assertEqual(called_url, HF_ROUTER_URL)
        self.assertEqual(called_kwargs["json"]["model"], "meta-llama/Llama-3.1-8B-Instruct")
        self.assertEqual(called_kwargs["timeout"], 15)

    @patch.dict(os.environ, {"HF_API_KEY": "test-dummy-key"}, clear=False)
    @patch("chatbot.requests.post")
    def test_http_402_returns_unavailable_message(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 402
        mock_resp.text = '{"error":"Purchase pre-paid credits"}'
        mock_post.return_value = mock_resp

        reply = self.bot.get_response("What are the symptoms of high blood pressure?")

        self.assertEqual(reply, FALLBACK_UNAVAILABLE_MESSAGE)
        self.assertNotIn("Purchase pre-paid credits", reply)

    @patch.dict(os.environ, {"HF_API_KEY": "test-dummy-key"}, clear=False)
    @patch("chatbot.requests.post")
    def test_timeout_returns_fallback(self, mock_post):
        mock_post.side_effect = requests.exceptions.Timeout("Request timed out")

        reply = self.bot.get_response("I have severe chest pain right now")

        self.assertEqual(reply, FALLBACK_GENERAL_MESSAGE)

    @patch("chatbot.requests.post")
    def test_missing_api_key_returns_fallback(self, mock_post):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("HF_API_KEY", None)
            with patch.object(chatbot_module, "HF_API_KEY", None):
                reply = self.bot.get_response("What is malaria?")

        self.assertEqual(reply, FALLBACK_GENERAL_MESSAGE)
        mock_post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
