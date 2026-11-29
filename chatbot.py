import os
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
HF_MODEL = os.getenv("HF_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
HF_ROUTER_URL = "https://router.huggingface.co/v1/chat/completions"

FALLBACK_UNAVAILABLE_MESSAGE = (
    "The chat assistant is temporarily unavailable. "
    "Please try again later or consult a healthcare professional."
)

FALLBACK_GENERAL_MESSAGE = (
    "Sorry, I couldn't connect to the AI Health Assistant service right now. "
    "Please try again later or consult a healthcare professional."
)


class HealthChatbot:
    def __init__(self):
        self.system_prompt = (
            "You are a general health information assistant for MediSync AI, "
            "an educational project and not a medical device. Follow these rules:\n"
            "1. Provide general health information in short, clear, plain language.\n"
            "2. Never provide a medical diagnosis or prescribe a treatment plan.\n"
            "3. Recommend consulting a qualified healthcare professional for personal medical advice.\n"
            "4. For emergencies (such as severe chest pain, trouble breathing, heavy bleeding, "
            "or thoughts of self-harm), tell the user to contact local emergency services immediately.\n"
            "5. Always remind users that this assistant is an educational project and not a medical device."
        )

    def get_response(self, user_message):
        api_key = os.getenv("HF_API_KEY") or HF_API_KEY
        if not api_key:
            return FALLBACK_GENERAL_MESSAGE

        model = os.getenv("HF_MODEL") or HF_MODEL
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_message},
            ],
            "max_tokens": 256,
            "temperature": 0.7,
        }

        try:
            response = requests.post(
                HF_ROUTER_URL,
                headers=headers,
                json=payload,
                timeout=15,
            )
            if response.status_code == 200:
                result = response.json()
                choices = result.get("choices")
                if isinstance(choices, list) and choices:
                    content = choices[0].get("message", {}).get("content", "")
                    if isinstance(content, str) and content.strip():
                        return content.strip()
                return FALLBACK_GENERAL_MESSAGE
            if response.status_code in (402, 429):
                return FALLBACK_UNAVAILABLE_MESSAGE
            return FALLBACK_GENERAL_MESSAGE
        except (requests.exceptions.RequestException, ValueError, KeyError, TypeError):
            return FALLBACK_GENERAL_MESSAGE


# Initialize the chatbot
chatbot = HealthChatbot()
