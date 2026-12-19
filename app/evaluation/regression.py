def compare(before, after, rules):
    reasons = []
    if before.get("error") or after.get("error"):
        reasons.append("adapter or metric failure")
    if after["score"] < rules.min_score:
        reasons.append("below threshold")
    left, right = before["metrics"], after["metrics"]
    for key in sorted(left.keys() | right.keys() | rules.minimums.keys()):
        if key not in right or key not in left:
            reasons.append(f"missing metric: {key}")
            continue
        if key in rules.critical and right[key] < 1:
            reasons.append(f"critical: {key}")
        if right[key] < rules.minimums.get(key, 0):
            reasons.append(f"below minimum: {key}")
        if left[key] - right[key] > rules.max_drop + 1e-12:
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
