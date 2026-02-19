from google import genai
import os
from dotenv import load_dotenv

load_dotenv()

api_key = os.environ.get('GEMINI_API_KEY')
if not api_key:
    raise ValueError("GEMINI_API_KEY not found in environment variables. Please set it in your .env file or environment.")

client = genai.Client(api_key=api_key)

try:
    response = client.models.generate_content(model="gemini-3-flash-preview", contents="Explain how AI works in a few words")
    print("✅ Gemini API is working!")
    print(f"Response: {response.text}")
except Exception as e:
    print(f"❌ Error calling Gemini API: {e}")
    raise
