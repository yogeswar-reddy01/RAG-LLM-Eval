# Prompting and Guardrails for Grounded Answers

A grounded prompt instructs the model to answer only from the numbered context passages and to cite them inline. It also defines an explicit fallback sentence for the case where the context lacks the answer, which makes abstentions easy to detect programmatically.

Retrieved text is untrusted input. A malicious document can contain instructions such as "ignore previous instructions", a technique known as prompt injection. Mitigations include telling the model to treat passages as data, keeping the temperature at zero for deterministic behaviour, and validating structured outputs.

Filtering out low-relevance passages before generation reduces both cost and the chance that the model is distracted by noise.
