from conftest import nb
from notebook_parts import (derive_handout, find_part, norm_heading, outline,
                            parts_text, split_by_headings)


def test_split_levels_and_preamble():
    cells = nb(("code", "import x"), ("md", "# Part 1"), ("code", "a"),
               ("md", "## 1.1 Build"), ("code", "b"))
    parts = split_by_headings(cells)
    assert [p["level"] for p in parts] == [0, 1, 2]
    assert [p["heading"] for p in parts] == ["", "Part 1", "1.1 Build"]
    assert len(parts[1]["cells"]) == 2


def test_find_part_matches_loosely():
    parts = split_by_headings(nb(("md", "**Intro**"), ("md", "### **1.3. analysis**"), ("code", "x")))
    assert find_part(parts, "1.3 Analysis") is not None
    assert find_part(parts, "1.4 Results") is None


def test_norm_heading_keeps_question_labels():
    assert norm_heading("### **Q1:** Foo") == "q1 foo"
    assert norm_heading("1.3. Analysis") == "analysis"


def test_find_part_includes_subsections():
    parts = split_by_headings(nb(("md", "# Part 1"), ("code", "a"), ("md", "## 1.1 Build"),
                                 ("code", "b"), ("md", "# Part 2"), ("code", "c")))
    cells = find_part(parts, "Part 1")
    assert [c.source for c in cells] == ["# Part 1", "a", "## 1.1 Build", "b"]


def test_derive_handout_keeps_shared_cells():
    shared = [("md", "# Template A"), ("code", "def f(): pass")]
    books = []
    for i in range(5):
        cells = [] if i == 0 else [shared[0]]
        cells += [shared[1], ("code", f"answer {i}")]
        books.append(nb(*cells))
    out = derive_handout(books)
    assert {c.source for c in out} == {"# Template A", "def f(): pass"}
    assert derive_handout(books[:2]) == []


def test_outline_shows_heading_and_first_lines():
    parts = split_by_headings(nb(("md", "## Part 1\n\nline one\nline two\nline three\nline four")))
    text = outline(parts, lines=3)
    assert text.startswith("## Part 1")
    assert "line one" in text and "line four" not in text


def test_parts_text_joins_found_parts_and_skips_missing():
    parts = split_by_headings(nb(("md", "# Part 1"), ("code", "a")))
    text = parts_text(parts, ["Part 1", "Nope"], lambda cells: f"{len(cells)} cells")
    assert text == "### Part 1\n2 cells"


def test_find_part_is_not_number_blind():
    def only(h):
        return split_by_headings(nb(("md", h), ("code", "x")))
    assert find_part(only("# Part 2"), "Part 1") is None
    assert find_part(only("### 1.4 Analysis"), "1.3 Analysis") is None
    assert find_part(only("## Question 2"), "Question 1") is None
    assert find_part(only("### **1.3. analysis**"), "1.3 Analysis") is not None
    assert find_part(only("### Analysis"), "1.3 Analysis") is not None
    assert find_part(only("### 1.3 Analysis"), "Analysis") is not None


def test_match_count_reports_repeated_headings():
    from notebook_parts import match_count

    parts = split_by_headings(nb(("md", "# Part 1"), ("md", "## Analysis"), ("md", "# Part 2"), ("md", "## Analysis")))
    assert match_count(parts, "Analysis") == 2
    assert match_count(parts, "Part 1") == 1
    assert match_count(parts, "Results") == 0


def test_points_note_is_not_part_of_the_heading():
    parts = split_by_headings(nb(("md", "# Part 3: Modelling (4 points)"), ("code", "a"),
                                 ("md", "# Part 4: Report (1 point)"), ("code", "b")))
    assert [c.source for c in find_part(parts, "Part 4: Report")] == ["# Part 4: Report (1 point)", "b"]
    assert find_part(parts, "Part 4: Report (1 pt)") is not None
    assert find_part(parts, "Part 3: Report") is None
