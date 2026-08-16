from src.correction.output_guard import extract_clean_line, is_suspicious_output


def test_extract_clean_line_normalizes_whitespace() -> None:
    assert extract_clean_line("  Python   có  lỗi.  ") == "Python có lỗi."


def test_guard_rejects_empty_and_multiple_line_outputs() -> None:
    assert is_suspicious_output("", "Tôi đang học phai thường.")
    assert is_suspicious_output(
        "Tôi đang học Python.\nGiải thích: sửa theo ngữ cảnh.",
        "Tôi đang học phai thường.",
    )


def test_guard_rejects_prompt_echo() -> None:
    assert is_suspicious_output(
        "You are an ASR correction engine; only return exactly one line.",
        "Tôi học phai thường.",
    )


def test_guard_rejects_extreme_length_changes() -> None:
    assert is_suspicious_output("Ngắn", "Đây là một câu STT có nhiều từ hơn hẳn.")
    assert is_suspicious_output(
        "Đây là một câu rất dài " * 20,
        "Câu ngắn.",
    )


def test_guard_rejects_severely_summarized_outputs_by_word_count() -> None:
    examples = [
        (
            "Nhóm kỹ thuật đã kiểm tra bản phát hành và ghi lại các lỗi cần sửa.",
            "Bản phát hành có lỗi.",
        ),
        (
            "Khách hàng cần gửi tài liệu trước cuộc họp vào sáng thứ hai tuần tới.",
            "Gửi tài liệu.",
        ),
    ]
    for raw_text, summarized_output in examples:
        assert is_suspicious_output(summarized_output, raw_text)


def test_guard_rejects_low_content_overlap_without_severe_length_change() -> None:
    raw_text = "Nhóm kỹ thuật đã kiểm tra bản phát hành và ghi lại các lỗi cần sửa."
    unrelated_output = "Khách hàng đã xác nhận kế hoạch cuộc họp và gửi phản hồi mới."
    assert is_suspicious_output(unrelated_output, raw_text)


def test_guard_rejects_missing_many_content_words_despite_similar_length() -> None:
    raw_text = (
        "Kỹ sư cần kiểm tra nhật ký hệ thống trước khi triển khai bản sửa lỗi."
    )
    summarized_output = (
        "Nhóm cần xem tài liệu dự án trước khi triển khai kế hoạch mới."
    )
    assert is_suspicious_output(summarized_output, raw_text)


def test_guard_rejects_replacement_of_confirmed_vocabulary_hint() -> None:
    raw_text = "The release candidate is ready for the customer demonstration."
    corrected_text = "The deployment candidate is ready for the customer demonstration."
    assert is_suspicious_output(corrected_text, raw_text, ["release candidate"])


def test_guard_accepts_single_line_similar_length_output() -> None:
    assert not is_suspicious_output(
        "Tôi đang học Python để viết công cụ.",
        "Tôi đang học phai thường để viết công cụ.",
    )
