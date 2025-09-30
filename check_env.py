# check_env.py
from dotenv import load_dotenv, find_dotenv
import os

p = find_dotenv()
print("dotenv path:", p if p else "NOT FOUND")
load_dotenv(p)

k = os.getenv("OPENAI_API_KEY")
print("OPENAI_API_KEY:", ("OK (starts " + k[:8] + "…)" if k else "MISSING"))
