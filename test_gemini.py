"""
Test Gemini AI untuk analisis berita forex
Pastikan GEMINI_API_KEY sudah di-set di .env
"""

import os
from dotenv import load_dotenv
from google import genai
import json
import re

# Load .env
load_dotenv()

# Get API key
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    print("❌ GEMINI_API_KEY not found in .env")
    print("Get free API key from: https://aistudio.google.com/app/apikey")
    exit()

# Create client (SDK baru)
client = genai.Client(api_key=GEMINI_API_KEY)

# ================================
# TEST CASES
# ================================

test_cases = [
    {
        "name": "GOOD NEWS FOR GOLD",
        "text": "Gold prices climbed sharply on Tuesday as investors moved their funds into safe-haven assets. Concerns over global economic growth and inflation pushed demand for gold higher.",
        "expected": "BUY"
    },
    {
        "name": "BAD NEWS FOR GOLD",
        "text": "Gold prices dropped as the U.S. dollar strengthened and investor confidence improved. Reduced safe-haven demand pressured gold.",
        "expected": "SELL"
    },
    {
        "name": "GOOD NEWS FOR USD",
        "text": "The US dollar rallied after strong employment data and hawkish Federal Reserve comments.",
        "expected": "BUY"
    },
    {
        "name": "BAD NEWS FOR EUR",
        "text": "The Euro dropped after ECB rate cuts and weak German manufacturing data.",
        "expected": "SELL"
    },
    {
        "name": "NEUTRAL NEWS",
        "text": "Gold prices remain stable as traders await the Fed decision.",
        "expected": None
    }
]

# ================================
# ANALYSIS FUNCTION
# ================================

def analyze_news(text):

    prompt = f"""
You are a professional forex trading analyst.

Analyze this news and decide if it is bullish or bearish.

NEWS:
{text}

RULES:
- GOLD: Fear/uncertainty = BUY, strong USD = SELL
- USD: Strong data/hawkish Fed = BUY
- EUR/GBP: Strong data = BUY, weak data = SELL
- JPY: Safe haven like gold

Return ONLY JSON:

{{
"asset": "GOLD/USD/EUR/GBP/JPY",
"direction": "BUY or SELL",
"confidence": 0-100,
"reasoning": "short explanation"
}}
"""

    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
            config={
                "response_mime_type": "application/json"
            }
        )

        text = response.text.strip()

        # Clean if wrapped
        text = re.sub(r"```json", "", text)
        text = re.sub(r"```", "", text)

        return json.loads(text)

    except Exception as e:
        print(f"❌ Error: {e}")
        return None

# ================================
# RUN TESTS
# ================================

print("=" * 80)
print("🤖 GEMINI AI FOREX NEWS ANALYSIS TEST")
print("=" * 80)

passed = 0
failed = 0

for i, test in enumerate(test_cases, 1):

    print(f"\n{'=' * 80}")
    print(f"TEST {i}: {test['name']}")
    print(f"{'=' * 80}")
    print(f"News: {test['text']}")

    result = analyze_news(test["text"])

    if result:
        print("\n🧠 GEMINI ANALYSIS:")
        print(f"Asset      : {result['asset']}")
        print(f"Direction  : {result['direction']}")
        print(f"Confidence : {result['confidence']}%")
        print(f"Reasoning  : {result['reasoning']}")

        is_correct = (test["expected"] is None) or (result["direction"] == test["expected"])

        print(f"\nExpected : {test['expected']}")
        print(f"Got      : {result['direction']}")

        if is_correct:
            print("✅ PASS")
            passed += 1
        else:
            print("❌ FAIL")
            failed += 1

    else:
        print("❌ ANALYSIS FAILED")
        failed += 1

# ================================
# RESULTS
# ================================

print("\n" + "=" * 80)
print("🏁 TEST RESULTS")
print("=" * 80)
print(f"✅ Passed: {passed}/{len(test_cases)}")
print(f"❌ Failed: {failed}/{len(test_cases)}")
print(f"📊 Success Rate: {(passed/len(test_cases)*100):.1f}%")
print("=" * 80)

if failed == 0:
    print("\n🎉 ALL TESTS PASSED!")
else:
    print(f"\n⚠️ {failed} test(s) failed.")
