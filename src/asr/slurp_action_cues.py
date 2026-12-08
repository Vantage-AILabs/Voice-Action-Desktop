"""Conservative, source-conditioned lexical action proposals, not semantic gold.

Offsets refer to the unchanged original sentence. Source entities retain priority.
No model, tokenizer, training operation or command execution is used here.
"""
POLICY_VERSION = "slurp-action-cues-v2-proposals"

QUERY_WORDS = "check find search show list read tell explain describe lookup"
REMOVE_WORDS = "remove delete cancel erase clear discard"
SOFT_PREFIX = {"hey", "hi", "olly", "alexa", "please", "ok", "okay", "google",
               "can", "could", "would", "will", "you", "i", "want", "need", "to", "just"}
CLAUSE_BOUNDARIES = {"and", "or", "but", "then", "because", "when", "if", "until", "before", "after"}

# Keys use the original scenario/action pair, not repaired or inferred intents.
# The second list holds nominal cues deliberately allowed without a VB POS tag.
RULES = {
    "alarm/set": ("set wake create make", ""),
    "alarm/remove": (REMOVE_WORDS + " stop disable snooze", ""),
    "audio/volume_up": ("increase raise speak talk", "louder"),
    "audio/volume_down": ("lower decrease reduce", "quieter softer"),
    "audio/volume_mute": ("mute silence stop speak talk", "quiet silent"),
    "audio/volume_other": ("change adjust set improve", ""),
    "calendar/set": ("set add create schedule remind book arrange", ""),
    "calendar/remove": (REMOVE_WORDS, ""),
    "cooking/recipe": ("cook prepare boil bake fry roast make", ""),
    "datetime/convert": ("convert change switch", ""),
    "email/addcontact": ("add save create", ""),
    "email/sendemail": ("send email mail reply write compose forward", ""),
    "email/querycontact": (QUERY_WORDS + " call provide", ""),
    "general/joke": ("tell joke laugh", ""),
    "iot/cleaning": ("clean vacuum activate start", ""),
    "iot/coffee": ("make brew prepare start", ""),
    "iot/hue_lightchange": ("change adjust set make switch", ""),
    "iot/hue_lightdim": ("dim lower reduce darken", "dimmer darker"),
    "iot/hue_lightoff": ("deactivate disable sleep", ""),
    "iot/hue_lighton": ("activate enable begin", ""),
    "iot/hue_lightup": ("brighten increase raise", "brighter"),
    "iot/wemo_off": ("deactivate disable", ""),
    "iot/wemo_on": ("activate enable start", ""),
    "lists/createoradd": ("create add make start put", ""),
    "lists/remove": (REMOVE_WORDS, ""),
    "music/dislikeness": ("dislike hate like enjoy play hear", "annoying"),
    "music/likeness": ("like love enjoy save remember add", "favourite favorite"),
    "music/settings": ("shuffle repeat skip loop randomize enable disable stop", "next previous"),
    "play/audiobook": ("play resume start continue read repeat rewind pause stop", ""),
    "play/game": ("play start open run", ""),
    "play/music": ("play listen hear start resume pause stop skip", ""),
    "play/podcasts": ("play start resume skip rewind pause stop find", "next previous"),
    "play/radio": ("play listen start tune", ""),
    "qa/currency": ("convert exchange", ""),
    "qa/definition": ("define mean describe explain", ""),
    "qa/factoid": (QUERY_WORDS + " locate", ""),
    "qa/maths": ("calculate solve divide subtract multiply add", ""),
    "qa/stock": (QUERY_WORDS + " update", ""),
    "recommendation/events": (QUERY_WORDS + " recommend suggest", ""),
    "recommendation/locations": (QUERY_WORDS + " recommend suggest", ""),
    "recommendation/movies": ("recommend suggest show find", ""),
    "social/post": ("post tweet send write publish", ""),
    "takeaway/order": ("order call place deliver", ""),
    "transport/taxi": ("book call schedule reserve find", ""),
    "transport/ticket": ("book buy reserve find", ""),
    "transport/traffic": (QUERY_WORDS, ""),
}

PARTICLE_RULES = {
    "alarm/set": [("wake", "up")],
    "alarm/remove": [("turn", "off"), ("switch", "off")],
    "audio/volume_up": [("turn", "up")],
    "audio/volume_down": [("turn", "down")],
    "audio/volume_mute": [("turn", "off"), ("switch", "off"), ("shut", "up")],
    "iot/cleaning": [("turn", "on"), ("switch", "on")],
    "iot/hue_lightdim": [("turn", "down")],
    "iot/hue_lightup": [("turn", "up")],
    "iot/hue_lightoff": [("turn", "off"), ("switch", "off"), ("shut", "off")],
    "iot/hue_lighton": [("turn", "on"), ("switch", "on")],
    "iot/wemo_off": [("turn", "off"), ("switch", "off"), ("shut", "off")],
    "iot/wemo_on": [("turn", "on"), ("switch", "on")],
    "play/music": [("turn", "on"), ("put", "on")],
    "play/radio": [("turn", "on"), ("switch", "on"), ("tune", "in")],
    "play/podcasts": [("go", "back")],
}


def align_tokens(row):
    text, cursor, aligned = row["sentence"], 0, []
    seen = set()
    for token in row["tokens"]:
        if token["id"] in seen or not token["surface"]:
            raise ValueError("Duplicate ID or empty token")
        seen.add(token["id"])
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        surface = token["surface"]
        original = text[cursor:cursor + len(surface)]
        if len(original) != len(surface) or not all(
            a == b or (a.isalpha() and b.isalpha() and a.casefold() == b.casefold())
            for a, b in zip(original, surface)
        ):
            raise ValueError("Source token does not align with original sentence")
        aligned.append({**token, "start": cursor, "end": cursor + len(surface),
                        "original": original})
        cursor += len(surface)
    if text[cursor:].strip():
        raise ValueError("Uncovered original text")
    return aligned


def propose_action_spans(row, entity_spans):
    text = row["sentence"]
    key = row["scenario"] + "/" + row["action"]
    words, nominal = RULES.get(key, (QUERY_WORDS, "") if row["action"] == "query" else ("", ""))
    particles = list(PARTICLE_RULES.get(key, []))
    if row["action"] == "query" or key in {"email/querycontact", "qa/factoid"}:
        particles += [("look", "up"), ("look", "for")]
    tokens = align_tokens(row)
    def forms(token):
        return {token["original"].casefold(), str(token.get("lemma") or "").casefold()}
    def covered(token):
        return any(token["start"] < span["end"] and span["start"] < token["end"] for span in entity_spans)
    def verb_or_prefix(index):
        return (str(tokens[index].get("pos", "")).startswith("VB") or
                all(t["original"].casefold() in SOFT_PREFIX for t in tokens[:index]))
    proposed = {}
    def add(index, rule):
        token = tokens[index]
        if covered(token):
            return
        k = (token["start"], token["end"])
        span = proposed.setdefault(k, dict(start=k[0], end=k[1], text=text[k[0]:k[1]],
            role="action_cue_proposal", source_token_id=token["id"], rules=[]))
        if rule not in span["rules"]:
            span["rules"].append(rule)
    # Match particle constructions first, including separated object pronouns.
    alternatives_by_head = {}
    for head, particle in particles:
        alternatives_by_head.setdefault(head, set()).add(particle)
    for head, alternatives in alternatives_by_head.items():
        for i, token in enumerate(tokens):
            if head not in forms(token) or covered(token) or not verb_or_prefix(i):
                continue
            for j in range(i + 1, min(i + 7, len(tokens))):
                t = tokens[j]
                matched_particles = alternatives & forms(t)
                if matched_particles:
                    particle = sorted(matched_particles)[0]
                    if not covered(t):
                        add(i, head + "..." + particle)
                        add(j, head + "..." + particle)
                    break
                if (t["original"].casefold() in CLAUSE_BOUNDARIES or
                        str(t.get("pos", "")).startswith("VB") or
                        not any(c.isalnum() for c in t["original"])):
                    break
    for i, token in enumerate(tokens):
        if forms(token) & set(words.split()) and verb_or_prefix(i):
            # SLURP sometimes tags the object noun 'list' as a verb. Only use
            # this ambiguous lemma when it occupies an explicit request prefix.
            list_is_request = all(t["original"].casefold() in SOFT_PREFIX for t in tokens[:i])
            if "list" not in forms(token) or list_is_request:
                add(i, "source_conditioned_verb")
        if token["original"].casefold() in set(nominal.split()):
            add(i, "source_conditioned_nominal")
    spans = [proposed[k] for k in sorted(proposed)]
    review_reasons = []
    if row["slurp_id"] == 4571:
        if text != "the wemo plug should be turned off on":
            raise ValueError("Pinned ambiguous-row reference changed")
        review_reasons.append("contradictory_trailing_off_on_requires_review")
        spans = []
    return dict(slurp_id=row["slurp_id"], reference_text=text, source_key=key,
                policy_version=POLICY_VERSION,
                status="requires_review" if review_reasons else "proposed" if spans else "no_explicit_cue_found" if words or nominal or particles else "no_rule",
                action_spans=spans, review_reasons=review_reasons,
                human_verified=False, semantic_scope_inferred=False)
