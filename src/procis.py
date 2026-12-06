"""Construct recommendation-time prefixes for the ProCIS augmentation study."""


def prefix_before_turn(record, target_index):
    """Index 0 is the post. A target index selects the turn withheld from input."""
    thread = record["thread"]
    if not 1 <= target_index <= len(thread):
        raise ValueError("Target must be an observed comment following the post")
    post = record["post"]
    return [
        {"speaker": post["author"], "text": f"{post['title']}\n{post['text']}".strip()},
        *[{"speaker": turn["author"], "text": turn["text"]} for turn in thread[:target_index - 1]],
    ]
