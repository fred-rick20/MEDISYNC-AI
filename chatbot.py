import os
import requests
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

HF_API_KEY = os.getenv("HF_API_KEY")
HF_MODEL = "tiiuae/falcon-7b-instruct"  # Open-access model for chat

class HealthChatbot:
    def __init__(self):
        self.system_prompt = (
            "You are a helpful medical assistant chatbot. Your role is to:\n"
            "1. Provide general health information and advice\n"
            "2. Help users understand medical terms and conditions\n"
            "3. Offer guidance on healthy lifestyle choices\n"
            "4. Direct users to seek professional medical help when necessary\n"
            "5. Maintain a professional and empathetic tone\n"
            "6. Never provide specific medical diagnoses or treatment plans\n"
            "7. Always encourage consulting healthcare professionals for serious concerns\n"
            "Remember to:\n"
            "- Be clear and concise\n"
            "- Use simple language when explaining medical terms\n"
            "- Include disclaimers about consulting healthcare professionals\n"
            "- Focus on general health information and education\n"
            "- Never replace professional medical advice"
        )

    def get_response(self, user_message):
        headers = {
            "Authorization": f"Bearer {HF_API_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "inputs": f"{self.system_prompt}\nUser: {user_message}\nAssistant:",
            "parameters": {"max_new_tokens": 256, "temperature": 0.7}
        }
        response = requests.post(
            f"https://api-inference.huggingface.co/models/{HF_MODEL}",
            headers=headers,
            json=payload
        )
        if response.status_code == 200:
            result = response.json()
            # Some models return a list, some a dict
            if isinstance(result, list):
                return result[0]['generated_text'].split("Assistant:")[-1].strip()
            elif isinstance(result, dict) and 'generated_text' in result:
                return result['generated_text'].split("Assistant:")[-1].strip()
            else:
                return str(result)
        else:
            return f"Sorry, I couldn't process your request. Error: {response.status_code} {response.text}"

# Initialize the chatbot
chatbot = HealthChatbot() 