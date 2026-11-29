import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
genai.configure(api_key=os.getenv('GOOGLE_API_KEY'))

print("Available Gemini models and their supported generation methods:")
for m in genai.list_models():
    print(f"Model: {m.name} | Supported methods: {m.supported_generation_methods}") 