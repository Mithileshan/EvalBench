def compare(before, after, rules):
    reasons = []
    if before.get("error") or after.get("error"):
        reasons.append("adapter or metric failure")
    if after["score"] < rules.min_score:
        reasons.append("below threshold")
    for key, value in before["metrics"].items():
        if value - after["metrics"].get(key, 0) > rules.max_drop:
            reasons.append(key)
    if rules.max_latency_ms and after["latency_ms"] > rules.max_latency_ms:
        reasons.append("latency budget")
    if rules.max_tokens and (after["tokens"] is None or after["tokens"] > rules.max_tokens):
        reasons.append("token budget or missing usage")
    if (rules.max_latency_increase_ms is not None and
            after["latency_ms"] - before["latency_ms"] > rules.max_latency_increase_ms):
        reasons.append("latency increase")
    if rules.max_token_increase is not None:
        if before["tokens"] is None or after["tokens"] is None:
            reasons.append("missing token usage")
        elif after["tokens"] - before["tokens"] > rules.max_token_increase:
            reasons.append("token increase")
    return reasons
