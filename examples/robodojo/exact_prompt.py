from itertools import zip_longest


def expand_camera_tokens(compact, marker, counts):
    if compact.count(marker) != len(counts) or any(type(count) is not int or count <= 0 for count in counts):
        raise ValueError("Camera placeholders do not match the native image patch grids")
    counts = iter(counts)
    expanded = []
    for token in compact:
        if token == marker:
            expanded.extend([marker] * next(counts))
        else:
            expanded.append(token)
    return expanded


def verify_prompt(result, expected):
    actual = result.get("prompt_token_ids")
    if not isinstance(actual, list):
        raise ValueError("Native serving endpoint did not attest its tokenized prompt")
    if actual != expected:
        first = next(index for index, pair in enumerate(zip_longest(actual, expected)) if pair[0] != pair[1])
        raise ValueError(f"Native prompt differs at offset {first}: received {actual[first : first + 4]}, expected {expected[first : first + 4]}; lengths {len(actual)}/{len(expected)}")
    if result["meta_info"]["prompt_tokens"] != len(expected):
        raise ValueError("Native scheduler prompt length differs from the attested tokenized input")
