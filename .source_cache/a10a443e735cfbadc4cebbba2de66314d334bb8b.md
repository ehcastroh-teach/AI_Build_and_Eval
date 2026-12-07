---
url: https://aistudio.google.com/docs/api-key
retrieved: 2026-12-07T00:00:00Z
session: orientation
---

Note: WebFetch returns an answer to a prompt, not the raw page. This file holds those extracted notes, not a byte copy of the page.
(https://ai.google.dev/gemini-api/docs/api-key answers with a 301 redirect to this URL.)

Extracted facts (Using Gemini API keys):
- Store the key in an environment variable rather than in code or config files; client libraries detect the variables automatically.
- "Set the environment variable GEMINI_API_KEY or GOOGLE_API_KEY." "If both are set, GOOGLE_API_KEY takes precedence."
- "Treat your Gemini API key like a password." "Never check API keys into source control systems like Git."
- Keep the key out of client-side code in production; set billing alerts; if you suspect a leak, create a new key, deploy it, then disable the old one.
