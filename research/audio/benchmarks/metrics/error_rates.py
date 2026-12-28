"""WER and CER scorers using the established benchmark normalization."""

import re


def _normalize(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s']", " ", text.lower()).split())


def _edit_ops(reference: list[str], hypothesis: list[str]) -> tuple[int, int, int]:
    distances = [[0] * (len(hypothesis) + 1) for _ in range(len(reference) + 1)]
    for index in range(len(reference) + 1):
        distances[index][0] = index
    for index in range(len(hypothesis) + 1):
        distances[0][index] = index
    for row in range(1, len(reference) + 1):
        for column in range(1, len(hypothesis) + 1):
            distances[row][column] = (
                distances[row - 1][column - 1]
                if reference[row - 1] == hypothesis[column - 1]
                else 1
                + min(
                    distances[row - 1][column - 1],
                    distances[row - 1][column],
                    distances[row][column - 1],
                )
            )
    substitutions = deletions = insertions = 0
    row, column = len(reference), len(hypothesis)
    while row or column:
        if (
            row
            and column
            and reference[row - 1] == hypothesis[column - 1]
            and distances[row][column] == distances[row - 1][column - 1]
        ):
            row -= 1
            column -= 1
        elif (
            row
            and column
            and distances[row][column] == distances[row - 1][column - 1] + 1
        ):
            substitutions += 1
            row -= 1
            column -= 1
        elif row and distances[row][column] == distances[row - 1][column] + 1:
            deletions += 1
            row -= 1
        else:
            insertions += 1
            column -= 1
    return substitutions, deletions, insertions


def compute_error_rates(reference: str, hypothesis: str) -> dict:
    reference_words = _normalize(reference).split()
    hypothesis_words = _normalize(hypothesis).split()
    word_errors = _edit_ops(reference_words, hypothesis_words)
    reference_chars = list(_normalize(reference).replace(" ", ""))
    hypothesis_chars = list(_normalize(hypothesis).replace(" ", ""))
    char_errors = _edit_ops(reference_chars, hypothesis_chars)
    return {
        "reference": " ".join(reference_words),
        "hypothesis": " ".join(hypothesis_words),
        "ref_words": len(reference_words),
        "wer": round(sum(word_errors) / len(reference_words), 4)
        if reference_words
        else 0.0,
        "word_errors": dict(zip(("sub", "del", "ins"), word_errors)),
        "ref_chars": len(reference_chars),
        "cer": round(sum(char_errors) / len(reference_chars), 4)
        if reference_chars
        else 0.0,
        "char_errors": dict(zip(("sub", "del", "ins"), char_errors)),
    }


class WERScorer:
    name = "wer"

    def score(self, reference: str, hypothesis: str) -> dict:
        result = compute_error_rates(reference, hypothesis)
        return {
            "wer": result["wer"],
            "ref_words": result["ref_words"],
            "word_errors": result["word_errors"],
        }


class CERScorer:
    name = "cer"

    def score(self, reference: str, hypothesis: str) -> dict:
        result = compute_error_rates(reference, hypothesis)
        return {
            "cer": result["cer"],
            "ref_chars": result["ref_chars"],
            "char_errors": result["char_errors"],
        }
