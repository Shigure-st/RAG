from src.models import MinimalSearchResults
from typing import List


def calculate_IoU(sources, result, k):
    source_list = result.retrieved_sources[:k]
    hit_count = 0

    for source in sources:
        iou_list = []
        for result_source in source_list:
            if not source.file_path == result_source.file_path:
                continue

            answer_firstindex = source.first_character_index
            answer_lastindex = source.last_character_index

            result_firstindex = int(result_source.first_character_index)
            result_lastindex = int(result_source.last_character_index)

            intersection = max(0, (min(answer_lastindex, result_lastindex) - max(answer_firstindex, result_firstindex)))
            answer_length = answer_lastindex - answer_firstindex
            result_length = result_lastindex - result_firstindex
            union = (answer_length + result_length) - intersection
            if union == 0:
                continue
            iou = intersection / union
            iou_list.append(iou)
        if any(iou > 0.05 for iou in iou_list):
            hit_count += 1

    if not sources:
        return 0.0
    question_score = hit_count / len(sources)

    return question_score
