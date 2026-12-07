---
url: https://aistudio.google.com/docs/caching
retrieved: 2026-12-07T00:00:00Z
session: 08_eval_suite_capstone (author N5)
---

Note: WebFetch returns an answer to a prompt, not the raw page. This file holds those extracted notes (what the author read), not a byte copy of the page.

Gemini API, Context caching (ai.google.dev/gemini-api/docs/caching redirects here with a 301)

- "Implicit caching is enabled by default on all Gemini 2.5 and newer models." No setup calls needed.
- Minimum input tokens for implicit caching: 4,096 for Gemini 4 and Gemini 3 models, 2,048 for Gemini 2.5 models.
- Cache discount table on the page (as read 2026-12-07): Gemini 4 models 95 percent; 3.8 Flash and 3.6 Flash 90 percent; 3.1 Pro Preview 90 percent (Standard, Priority) and 80 percent (Flex, Batch). No storage fee listed for implicit caching. The table does not list 3.1 Flash-Lite or 2.5 Flash-Lite.
- Caching is opportunistic: no guaranteed retention or savings. Entries are kept in RAM with a best-effort TTL of up to 24 hours.
- Explicit caches with custom TTLs need Gemini 3 or 2.5 models with generateContent; Gemini 4 and the Interactions API support implicit caching only.
- Cached tokens are reported in usage.total_cached_tokens (Interactions API) or usage_metadata.cached_content_token_count (generateContent).
