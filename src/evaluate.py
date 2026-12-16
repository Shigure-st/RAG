from src.models import MinimalSearchResults
from typing import List


def calculate_iou(source, result_source):
    if not source.file_path == result_source.file_path:
        return 0.0

    answer_first_index = source.first_character_index
    answer_last_index = source.last_character_index
    result_first_index = int(result_source.first_character_index)
    result_last_index = int(result_source.last_character_index)

    intersection = max(0, (min(answer_last_index, result_last_index) - max(answer_first_index, result_first_index)))
    answer_length = answer_last_index - answer_first_index
    result_length = result_last_index - result_first_index
    union = (answer_length + result_length) - intersection

    if union == 0:
        return 0.0
    return intersection / union

def calculate_recall_at_k(sources, result, k):
    if not sources:
        return 0.0

    source_list = result.retrieved_sources[:k]
    hit_count = 0.0

    for source in sources:
        if any(calculate_iou(source, res_source) > 0.05 for res_source in source_list):
            hit_count += 1.0

    return hit_count / len(sources)
