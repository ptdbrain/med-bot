from app.ingestion.layout import Line, analyze_lines, blocks_to_markdown, order_blocks
from app.schemas.extraction import TextBlock

LEFT = [
    "Tăng huyết áp là tình trạng huyết áp tâm thu",
    "từ 140 mmHg trở lên khi đo nhiều lần trong",
    "các lần khám khác nhau, cần theo dõi định kỳ.",
]
RIGHT = [
    "Natri máu bình thường khoảng 135-145 mmol/L,",
    "hạ natri máu khi Na+ dưới 135 mmol/L có thể",
    "gây lú lẫn, buồn nôn và cần được đánh giá sớm.",
]


def _column(texts, x0, x1, top, *, step=0.025, size=10.5, method="text"):
    return [
        Line(text, (x0, top + step * index, x1, top + step * index + 0.018), method=method, font_size=size)
        for index, text in enumerate(texts)
    ]


def _interleave(left, right):
    lines = []
    for pair in zip(left, right):
        lines.extend(pair)
    return lines


def _markdown(lines, **kwargs):
    return blocks_to_markdown(analyze_lines(lines, page_number=1, **kwargs).blocks)


def test_two_columns_are_read_column_by_column_after_spanning_title():
    title = Line("Chương 1. Rối loạn tuần hoàn và điện giải", (0.08, 0.06, 0.92, 0.1), font_size=18)
    lines = [title] + _interleave(_column(LEFT, 0.08, 0.47, 0.15), _column(RIGHT, 0.53, 0.92, 0.15))

    text = _markdown(lines)

    assert text == ("# Chương 1. Rối loạn tuần hoàn và điện giải\n\n" + " ".join(LEFT) + "\n\n" + " ".join(RIGHT))


def test_spanning_block_between_column_bands_keeps_band_order():
    lines = (
        _column(LEFT, 0.08, 0.47, 0.1)
        + _column(RIGHT, 0.53, 0.92, 0.1)
        + [Line("Hình 1. Đường cong huyết áp theo tuổi và giới tính", (0.1, 0.3, 0.9, 0.32), font_size=10.5)]
        + _column(["Đoạn trái phía dưới một.", "Đoạn trái phía dưới hai.", "Đoạn trái phía dưới ba."], 0.08, 0.47, 0.4)
        + _column(["Đoạn phải phía dưới một.", "Đoạn phải phía dưới hai.", "Đoạn phải phía dưới ba."], 0.53, 0.92, 0.4)
    )

    result = analyze_lines(lines, page_number=1)
    texts = [block.text for block in result.blocks]

    assert [block.kind for block in result.blocks] == ["paragraph", "paragraph", "caption", "paragraph", "paragraph"]
    assert texts[0].startswith("Tăng huyết áp") and texts[1].startswith("Natri máu")
    assert texts[2].startswith("Hình 1.")
    assert texts[3].startswith("Đoạn trái") and texts[4].startswith("Đoạn phải")


def test_single_ragged_column_is_not_split():
    lines = _column(
        ["Ngắn.", "Một dòng dài hơn ở giữa trang này.", "Ngắn nữa.", "Câu cuối cùng cũng khá dài ở đây."],
        0.1,
        0.5,
        0.2,
        step=0.06,
    )

    text = _markdown(lines)

    assert text.split("\n\n") == [
        "Ngắn.",
        "Một dòng dài hơn ở giữa trang này.",
        "Ngắn nữa.",
        "Câu cuối cùng cũng khá dài ở đây.",
    ]


def _row(cells, top, xs=(0.1, 0.4, 0.7), height=0.018):
    return [
        Line(text, (x, top, x + 0.05 + 0.008 * len(text), top + height), font_size=10.5)
        for x, text in zip(xs, cells)
        if text
    ]


def test_table_rows_and_caption_become_markdown():
    lines = [Line("Bảng 1. Giá trị tham chiếu xét nghiệm", (0.1, 0.1, 0.6, 0.12), font_size=10.5)]
    rows = [("Xét nghiệm", "Giá trị", "Đơn vị"), ("Natri", "135-145", "mmol/L"), ("Kali", "3,5-5,0", "mmol/L")]
    for index, cells in enumerate(rows):
        lines += _row(cells, 0.14 + 0.03 * index)
    # Wrapped first-column cell: "Glucose lúc" / "đói" in the same row.
    lines += _row(("Glucose lúc", "3,9-5,5", "mmol/L"), 0.23)
    lines += _row(("đói", "", ""), 0.249)

    result = analyze_lines(lines, page_number=1)

    assert [block.kind for block in result.blocks] == ["caption", "table"]
    assert result.blocks[1].text == (
        "| Xét nghiệm | Giá trị | Đơn vị |\n"
        "| --- | --- | --- |\n"
        "| Natri | 135-145 | mmol/L |\n"
        "| Kali | 3,5-5,0 | mmol/L |\n"
        "| Glucose lúc đói | 3,9-5,5 | mmol/L |"
    )
    assert "table_structure_uncertain" not in result.warnings
    assert result.metrics["tables"] == 1


def test_table_with_cell_crossing_columns_is_flagged_not_gridded():
    lines = [Line("Bảng 2. Liều tham khảo", (0.1, 0.1, 0.5, 0.12), font_size=10.5)]
    lines += _row(("Thuốc", "Liều", "Ghi chú"), 0.14)
    lines += _row(("A", "5 mg", "Uống"), 0.17)
    lines.append(Line("Không dùng khi suy thận nặng hoặc dị ứng", (0.1, 0.2, 0.75, 0.218), font_size=10.5))
    lines += _row(("B", "10 mg", "Tiêm"), 0.23)

    result = analyze_lines(lines, page_number=1)
    table = next(block for block in result.blocks if block.kind == "table")

    assert "table_structure_uncertain" in result.warnings
    assert not table.text.startswith("|")
    assert table.text.splitlines()[:2] == ["Thuốc | Liều | Ghi chú", "A | 5 mg | Uống"]


def test_two_text_columns_are_not_mistaken_for_a_table():
    lines = _interleave(_column(LEFT, 0.08, 0.47, 0.15), _column(RIGHT, 0.53, 0.92, 0.15))

    result = analyze_lines(lines, page_number=1)

    assert [block.kind for block in result.blocks] == ["paragraph", "paragraph"]
    assert result.metrics.get("tables", 0) == 0


def test_list_items_keep_indented_continuations():
    lines = [
        Line("Dấu hiệu cảnh báo", (0.1, 0.1, 0.4, 0.12), font_size=10.5, bold=True),
        Line("• Đau ngực kéo dài trên 20 phút, lan lên", (0.1, 0.14, 0.6, 0.158), font_size=10.5),
        Line("vai trái hoặc hàm", (0.13, 0.163, 0.35, 0.181), font_size=10.5),
        Line("• Khó thở đột ngột", (0.1, 0.186, 0.4, 0.204), font_size=10.5),
        Line(
            "Sau đó là một đoạn văn bình thường dài vừa phải để làm nội dung.", (0.1, 0.24, 0.9, 0.258), font_size=10.5
        ),
        Line("Đoạn văn này tiếp tục ở dòng thứ hai của nó.", (0.1, 0.263, 0.7, 0.281), font_size=10.5),
    ]

    result = analyze_lines(lines, page_number=1)

    assert [block.kind for block in result.blocks] == ["heading", "list", "paragraph"]
    assert result.blocks[0].level == 3
    assert blocks_to_markdown(result.blocks) == (
        "### Dấu hiệu cảnh báo\n\n"
        "- Đau ngực kéo dài trên 20 phút, lan lên vai trái hoặc hàm\n- Khó thở đột ngột\n\n"
        "Sau đó là một đoạn văn bình thường dài vừa phải để làm nội dung. Đoạn văn này tiếp tục ở dòng thứ hai của nó."
    )


def test_multi_line_heading_is_one_block():
    lines = [
        Line("Chương 2. Rối loạn nước", (0.1, 0.08, 0.7, 0.11), font_size=18),
        Line("và điện giải ở người lớn", (0.1, 0.115, 0.6, 0.145), font_size=18),
        Line("Nội dung chương bắt đầu tại đây với một câu đủ dài.", (0.1, 0.17, 0.9, 0.188), font_size=10.5),
    ]

    result = analyze_lines(lines, page_number=1)

    assert result.blocks[0].kind == "heading"
    assert result.blocks[0].text == "Chương 2. Rối loạn nước và điện giải ở người lớn"
    assert result.blocks[0].level == 1


def test_paragraph_breaks_on_gap_and_indent():
    lines = [
        Line("Đoạn một dòng một khá dài để lấp đầy chiều rộng cột văn bản.", (0.1, 0.1, 0.9, 0.118), font_size=10.5),
        Line("Đoạn một dòng hai kết thúc.", (0.1, 0.123, 0.5, 0.141), font_size=10.5),
        Line("Đoạn hai thụt đầu dòng bắt đầu ở đây và vẫn còn tiếp tục.", (0.15, 0.146, 0.9, 0.164), font_size=10.5),
        Line("Đoạn hai dòng hai.", (0.1, 0.169, 0.4, 0.187), font_size=10.5),
        Line("Đoạn ba sau khoảng trống lớn.", (0.1, 0.23, 0.6, 0.248), font_size=10.5),
    ]

    blocks = analyze_lines(lines, page_number=1).blocks

    assert [block.text for block in blocks] == [
        "Đoạn một dòng một khá dài để lấp đầy chiều rộng cột văn bản. Đoạn một dòng hai kết thúc.",
        "Đoạn hai thụt đầu dòng bắt đầu ở đây và vẫn còn tiếp tục. Đoạn hai dòng hai.",
        "Đoạn ba sau khoảng trống lớn.",
    ]


def test_ocr_heading_uses_line_height_and_methods_do_not_mix():
    lines = [
        Line("Tiêu đề trên ảnh", (0.1, 0.05, 0.6, 0.11), method="ocr", confidence=0.9),
        Line("Dòng chữ thường thứ nhất trong ảnh chụp.", (0.1, 0.15, 0.8, 0.18), method="ocr", confidence=0.8),
        Line("Dòng chữ thường thứ hai trong ảnh chụp.", (0.1, 0.185, 0.8, 0.215), method="ocr", confidence=0.6),
        Line("Chú thích gốc của PDF nằm ngay bên dưới.", (0.1, 0.22, 0.8, 0.25), method="text"),
    ]

    blocks = analyze_lines(lines, page_number=2).blocks

    assert [(block.kind, block.method) for block in blocks] == [
        ("heading", "ocr"),
        ("paragraph", "ocr"),
        ("paragraph", "text"),
    ]
    assert blocks[1].confidence is not None and 0.6 < blocks[1].confidence < 0.8
    assert blocks[1].block_id == "p2-b1" and blocks[1].page_number == 2


def test_same_row_segments_join_with_a_space():
    lines = [
        Line("Họ tên:", (0.1, 0.1, 0.2, 0.118), font_size=10.5),
        Line("Nguyễn Văn A (giả định)", (0.32, 0.1, 0.6, 0.118), font_size=10.5),
    ]

    assert _markdown(lines) == "Họ tên: Nguyễn Văn A (giả định)"


def test_unpositioned_lines_keep_order_and_group_lists():
    lines = [Line("Tiêu đề không vị trí"), Line("• mục một"), Line("• mục hai"), Line("Đoạn cuối.")]

    blocks = analyze_lines(lines, page_number=1).blocks

    assert [block.kind for block in blocks] == ["paragraph", "list", "paragraph"]
    assert blocks_to_markdown(blocks) == "Tiêu đề không vị trí\n\n- mục một\n- mục hai\n\nĐoạn cuối."


def test_order_blocks_reads_columns_for_positioned_blocks():
    def block(index, text, bbox):
        return TextBlock(f"b{index}", 1, "paragraph", text, bbox=bbox)

    blocks = [
        block(0, "R1", (0.55, 0.1, 0.9, 0.12)),
        block(1, "L1", (0.1, 0.1, 0.45, 0.12)),
        block(2, "R2", (0.55, 0.13, 0.9, 0.15)),
        block(3, "L2", (0.1, 0.13, 0.45, 0.15)),
        block(4, "R3", (0.55, 0.16, 0.9, 0.18)),
        block(5, "L3", (0.1, 0.16, 0.45, 0.18)),
        block(6, "no position", None),
    ]

    assert [b.text for b in order_blocks(blocks)] == ["L1", "L2", "L3", "R1", "R2", "R3", "no position"]


def test_two_text_columns_directly_above_a_table_stay_text():
    lines = _column(LEFT, 0.08, 0.47, 0.1) + _column(RIGHT, 0.53, 0.92, 0.1)
    rows = [("Xét nghiệm", "Giá trị", "Đơn vị"), ("Natri", "135-145", "mmol/L"), ("Kali", "3,5-5,0", "mmol/L")]
    for index, cells in enumerate(rows):
        lines += _row(cells, 0.19 + 0.03 * index, xs=(0.08, 0.38, 0.66))

    result = analyze_lines(lines, page_number=1)

    assert [block.kind for block in result.blocks] == ["paragraph", "paragraph", "table"]
    assert result.blocks[0].text == " ".join(LEFT)
    assert result.blocks[2].text.startswith("| Xét nghiệm | Giá trị | Đơn vị |")
    assert "table_structure_uncertain" not in result.warnings
