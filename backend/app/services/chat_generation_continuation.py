"""Bounded continuation prompt assembly and overlap-safe segment merging.

Used by ``ChatGenerationWorker`` when an LLM call terminates with
``finish_reason == MAX_TOKENS`` so long-form answers can complete reliably
without repeating earlier text, losing citations, or entering unbounded loops.
"""
from __future__ import annotations

from dataclasses import dataclass

from app.rag.prompt_builder import sanitize_prompt_section_content

DEFAULT_MAX_CONTINUATION_ATTEMPTS = 3
DEFAULT_CONTINUATION_TAIL_CHARS = 6000
MIN_OVERLAP_CHARS = 8
MAX_OVERLAP_WINDOW_CHARS = 2000
MIN_PROGRESS_CHARS_ON_CONTINUED_TRUNCATION = 4


@dataclass(frozen=True)
class ContinuationMergeResult:
    """Outcome of merging one continuation segment onto accumulated output."""

    merged_text: str
    appended_text: str
    overlap_chars: int
    is_valid_progress: bool
    reject_reason: str | None = None


def build_continuation_prompt(
    original_prompt: str,
    accumulated_text: str,
    *,
    attempt: int,
    max_attempts: int,
    max_tail_chars: int = DEFAULT_CONTINUATION_TAIL_CHARS,
) -> str:
    """Build a grounded continuation prompt preserving original evidence and citations.

    The original prompt (containing ``<DOCUMENT_EVIDENCE>`` or ``<WEB_EVIDENCE>``,
    ``<USER_QUERY>``, and source numbering) is retained intact so citation markers
    such as ``[Source X]`` remain grounded across continuation calls. The already
    generated partial text is bounded to ``max_tail_chars`` so prompt size never
    grows unboundedly across multiple attempts.
    """
    bounded_tail = max(500, int(max_tail_chars))
    safe_partial = sanitize_prompt_section_content(
        accumulated_text, "PARTIAL_ASSISTANT_RESPONSE"
    )
    if len(safe_partial) > bounded_tail:
        safe_partial = "[...earlier portion omitted...]\n" + safe_partial[-bounded_tail:]

    return (
        f"{original_prompt}\n\n"
        "<PARTIAL_ASSISTANT_RESPONSE>\n"
        f"{safe_partial}\n"
        "</PARTIAL_ASSISTANT_RESPONSE>\n\n"
        f"Continuation request ({attempt} of {max_attempts}): "
        "Your previous response stopped before finishing due to the output length limit. "
        "Continue seamlessly from the exact point where <PARTIAL_ASSISTANT_RESPONSE> ends. "
        "Do not repeat, restart, or summarize text that was already written. "
        "Do not add introductory remarks such as 'Continuing from above'. "
        "If the previous text ended mid-word, mid-sentence, mid-equation, or mid-citation, "
        "complete it cleanly and continue in the same language, formatting, and `[Source X]` "
        "citation style until the answer is genuinely complete."
    )


def _longest_suffix_prefix_overlap(
    left: str,
    right: str,
    *,
    min_overlap: int,
    max_window: int,
) -> int:
    """Return the longest suffix of ``left`` equal to a prefix of ``right``."""
    limit = min(len(left), len(right), max_window)
    if limit < min_overlap:
        return 0
    left_tail = left[-limit:]
    for size in range(limit, min_overlap - 1, -1):
        if left_tail.endswith(right[:size]):
            return size
    return 0


def _join_without_overlap(accumulated_text: str, appended_text: str) -> str:
    """Join two non-overlapping segments while preserving mid-word and decimal splits."""
    if not accumulated_text or not appended_text:
        return accumulated_text + appended_text

    last_char = accumulated_text[-1]
    first_char = appended_text[0]

    # Insert a separating space after sentence-ending punctuation when the next
    # segment begins directly with a word, unless it is a decimal number split
    # such as "3." + "14".
    if last_char in ".!?" and first_char.isalnum():
        is_decimal_split = (
            last_char == "."
            and len(accumulated_text) >= 2
            and accumulated_text[-2].isdigit()
            and first_char.isdigit()
        )
        if not is_decimal_split:
            return f"{accumulated_text} {appended_text}"

    # Keep adjacent citation brackets separated when split right between markers.
    if last_char == "]" and first_char == "[":
        return f"{accumulated_text} {appended_text}"

    return accumulated_text + appended_text


def merge_continuation_segment(
    accumulated_text: str,
    continuation_text: str,
    *,
    min_overlap_chars: int = MIN_OVERLAP_CHARS,
    max_overlap_window_chars: int = MAX_OVERLAP_WINDOW_CHARS,
) -> ContinuationMergeResult:
    """Deduplicate leading overlap and validate that continuation makes real progress."""
    if not continuation_text or not continuation_text.strip():
        return ContinuationMergeResult(
            merged_text=accumulated_text,
            appended_text="",
            overlap_chars=0,
            is_valid_progress=False,
            reject_reason="empty",
        )

    if not accumulated_text:
        return ContinuationMergeResult(
            merged_text=continuation_text,
            appended_text=continuation_text,
            overlap_chars=0,
            is_valid_progress=True,
        )

    stripped_cont = continuation_text.strip()
    acc_rstripped = accumulated_text.rstrip()
    recent_window = max(len(stripped_cont) * 2, max_overlap_window_chars)
    recent_tail = accumulated_text[-recent_window:]

    # Pure repetition guard:
    # - Always reject if the continuation verbatim repeats the exact ending of accumulated text.
    # - Reject if a multi-word clause (>= 24 chars) already appears verbatim in the recent tail
    #   (while allowing short valid endings such as "." or "[Source 1]." that appeared earlier).
    if acc_rstripped.endswith(stripped_cont) or (
        len(stripped_cont) >= 24 and stripped_cont in recent_tail
    ):
        return ContinuationMergeResult(
            merged_text=accumulated_text,
            appended_text="",
            overlap_chars=len(stripped_cont),
            is_valid_progress=False,
            reject_reason="duplicate",
        )

    # 1. Exact suffix-prefix overlap.
    overlap = _longest_suffix_prefix_overlap(
        accumulated_text,
        continuation_text,
        min_overlap=min_overlap_chars,
        max_window=max_overlap_window_chars,
    )
    if overlap > 0:
        appended = continuation_text[overlap:]
        if not appended.strip():
            return ContinuationMergeResult(
                merged_text=accumulated_text,
                appended_text="",
                overlap_chars=overlap,
                is_valid_progress=False,
                reject_reason="duplicate",
            )
        return ContinuationMergeResult(
            merged_text=accumulated_text + appended,
            appended_text=appended,
            overlap_chars=overlap,
            is_valid_progress=True,
        )

    # 2. Boundary-whitespace-tolerant overlap (e.g., accumulated ends with space
    # or continuation starts with a newline before repeating the last phrase).
    cont_lstripped = continuation_text.lstrip()
    leading_ws_len = len(continuation_text) - len(cont_lstripped)
    trailing_ws_len = len(accumulated_text) - len(acc_rstripped)
    if leading_ws_len <= 4 and (leading_ws_len > 0 or trailing_ws_len > 0):
        ws_overlap = _longest_suffix_prefix_overlap(
            acc_rstripped,
            cont_lstripped,
            min_overlap=min_overlap_chars,
            max_window=max_overlap_window_chars,
        )
        if ws_overlap > 0:
            appended = cont_lstripped[ws_overlap:]
            if not appended.strip():
                return ContinuationMergeResult(
                    merged_text=accumulated_text,
                    appended_text="",
                    overlap_chars=ws_overlap,
                    is_valid_progress=False,
                    reject_reason="duplicate",
                )
            if trailing_ws_len > 0 and appended.startswith(" "):
                appended = appended[1:]
            return ContinuationMergeResult(
                merged_text=accumulated_text + appended,
                appended_text=appended,
                overlap_chars=ws_overlap,
                is_valid_progress=True,
            )

    merged = _join_without_overlap(accumulated_text, continuation_text)
    appended = merged[len(accumulated_text):]
    return ContinuationMergeResult(
        merged_text=merged,
        appended_text=appended,
        overlap_chars=0,
        is_valid_progress=True,
    )
