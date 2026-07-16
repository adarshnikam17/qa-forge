import os
import json
from dotenv import load_dotenv
from groq import Groq
from prompt_builder import build_qa_prompt
from schemas import TestcaseGenerationResponse

# Load .env
load_dotenv()

# Initialize Groq client
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def generate_test_cases(jira_data: dict) -> dict:
    prompt = build_qa_prompt(jira_data)

    schema_json = TestcaseGenerationResponse.schema_json()

    try:
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": f"You are a test generator. Output strictly in JSON format matching this schema: {schema_json}"
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            response_format={"type": "json_object"}
        )

        ai_output = response.choices[0].message.content
        return json.loads(ai_output)

    except Exception as e:
        print(f"AI Error: {e}")
        return {"error": "Failed to generate test cases"}