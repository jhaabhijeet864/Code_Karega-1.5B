import os
from google import genai
client = genai.Client(api_key=os.environ.get("GOOGLE_API_KEY"))
for m in client.models.list():
    if "flash" in m.name or "pro" in m.name:
        print(m.name)
