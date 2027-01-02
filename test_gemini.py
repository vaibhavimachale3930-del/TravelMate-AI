
import os
from dotenv import load_dotenv
from google import genai

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

client = genai.Client(api_key=api_key)

print("Connecting to Gemini...")

try:
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite"
        contents="Plan a 3-day Goa trip under 10000 rupees."
    )

    print("\nGemini Response:\n")
    print(response.text)

except Exception as e:
    print("\nGemini Error:", e)
