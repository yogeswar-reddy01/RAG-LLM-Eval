# Observability for LLM Applications

Production LLM services need the same telemetry as any backend, plus signals that are specific to models. Track end-to-end latency with percentiles such as p50 and p95, because averages hide slow outliers. Break latency down by stage, for example query rewriting, retrieval and generation, to find the bottleneck.

Token usage drives cost, so log prompt and completion tokens per request. Tracing tools such as LangSmith record each step of a chain with its inputs, outputs, latency and token counts, which makes it possible to debug a bad answer after the fact.

Quality signals matter as well. Counting abstentions and tracking evaluation scores over time reveals regressions after a prompt, model or index change.
