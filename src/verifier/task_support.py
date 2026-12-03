"""Check whether real, scored requests support deployment of the task head."""
from collections import Counter


def task_support(reserve, temperature, policy):
    """Each input contains real eligible rows for one profile and one producer."""
    seen_requests, seen_families = {}, {}

    def counts(rows, split):
        requests, families = Counter(), {0: set(), 1: set()}
        for row in rows:
            request, family, label = row["request_id"], row["family_id"], row["y_task"]
            if not isinstance(request, str) or not request.strip():
                raise ValueError("A request ID is required.")
            if not isinstance(family, str) or not family.strip():
                raise ValueError("A family ID is required.")
            if request in seen_requests:
                raise ValueError(f"Repeated request: {request}")
            seen_requests[request] = split
            if seen_families.setdefault(family, split) != split:
                raise ValueError(f"Family crosses task support splits: {family}")
            if label is None:
                continue
            if type(label) is not int or label not in (0, 1):
                raise ValueError("Task labels must be 0, 1 or null.")
            requests[label] += 1
            families[label].add(family)
        return requests, families

    fit_counts, fit_families = counts(reserve, "reserve")
    temp_counts, temp_families = counts(temperature, "temperature")
    policy_counts, policy_families = counts(policy, "policy")
    combined = temp_counts + policy_counts
    combined_families = {
        label: temp_families[label] | policy_families[label] for label in (0, 1)
    }

    def summarize(requests, families):
        return {label: {"requests": requests[label], "families": len(families[label])}
                for label in (0, 1)}

    return {
        "supported": all(
            fit_counts[label] >= 100 and combined[label] >= 100
            and len(fit_families[label]) >= 30 and len(combined_families[label]) >= 30
            and temp_counts[label] > 0 and policy_counts[label] > 0
            for label in (0, 1)
        ),
        "reserve": summarize(fit_counts, fit_families),
        "temperature": summarize(temp_counts, temp_families),
        "policy": summarize(policy_counts, policy_families),
        "temperature_and_policy": summarize(combined, combined_families),
    }
