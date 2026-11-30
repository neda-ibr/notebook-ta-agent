from conftest import make_roster_sheet
import roster

GB = {"first_row": 3, "first_name_col": "A", "last_name_col": "B", "id_col": "C", "email_col": "E"}


def _roster():
    ws = make_roster_sheet([
        ("Ada", "Byron", 400001.0, "ada.byron@uni.edu"),
        ("Jane", "Doe", 31234.0, "jdoe@uni.edu"),
        ("Ayşe", "Çelik", 555, "acelik@uni.edu"),
    ])
    return roster.read_roster(ws, GB)


def test_lms_folder_matches_by_login():
    r = _roster()
    assert roster.match_row("Ada Byron_(ada.byron)_400001 assignsubmission_file/HW.ipynb", r) == 3


def test_file_name_matches_by_id():
    assert roster.match_row("sub/Jane_Doe_31234_lab2.ipynb", _roster()) == 4


def test_name_match_ignores_accents_and_case():
    assert roster.match_row("sub/AYSE_ÇELIK_hw.ipynb", _roster()) == 5


def test_login_must_be_whole_token():
    ws = make_roster_sheet([("A", "One", 1, "ali@u.edu"), ("B", "Two", 2, "alican@u.edu")])
    r = roster.read_roster(ws, GB)
    assert roster.match_row("(alican)_1 f/n.ipynb", r) == 4


def test_ambiguous_name_is_unmatched():
    ws = make_roster_sheet([("Ali", "Can", 1, "a@u.edu"), ("Ali", "Can", 2, "b@u.edu")])
    assert roster.match_row("sub/Ali_Can_hw.ipynb", roster.read_roster(ws, GB)) is None


def test_missing_columns_skip_steps():
    ws = make_roster_sheet([("Ali", "Can", 1, "a@u.edu")])
    r = roster.read_roster(ws, {"first_row": 3, "first_name_col": "A", "last_name_col": "B"})
    assert r[0]["login"] == "" and r[0]["sid"] == ""
    assert roster.match_row("sub/Ali_Can.ipynb", r) == 3


def test_group_submissions_groups_folder_files(tmp_path):
    r = _roster()
    d = tmp_path / "Ada Byron_(ada.byron)_400001 assignsubmission_file"
    d.mkdir()
    (d / "a.ipynb").write_text("{}")
    (d / "report.docx").write_text("x")
    (d / "notes.txt").write_text("x")
    fake = tmp_path / "fake.ipynb"
    fake.mkdir()
    (fake / "n.txt").write_text("x")
    paths = [str(p) for p in tmp_path.rglob("*")]
    groups = roster.group_submissions(paths, r)
    assert len(groups) == 1
    ident, files = groups[0]
    assert ident == {"row": 3, "tag": "ada.byron", "name": "Ada Byron"}
    assert sorted(f.name for f in files) == ["a.ipynb", "report.docx"]


def test_unmatched_group_uses_folder_name(tmp_path):
    d = tmp_path / "mystery"
    d.mkdir()
    (d / "a.ipynb").write_text("{}")
    (ident, files), = roster.group_submissions([str(d / "a.ipynb")], _roster())
    assert ident["row"] is None and ident["tag"] == "mystery"


def _touch(tmp_path, *rels):
    out = []
    for rel in rels:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("{}")
        out.append(str(p))
    return out


def _name_roster(rows):
    return roster.read_roster(make_roster_sheet(rows), {"first_row": 3, "first_name_col": "A", "last_name_col": "B"})


def test_short_login_is_not_matched():
    ws = make_roster_sheet([("Al", "One", 1, "x@u.edu"), ("Bob", "Lee", 2, "bl@u.edu")])
    assert roster.match_row("x/Bob_Lee_hw.ipynb", roster.read_roster(ws, GB)) == 4


def test_flat_folder_name_only_students_get_unique_tags(tmp_path):
    r = _name_roster([("Ann", "Lee", None, None), ("Bob", "Ray", None, None)])
    paths = _touch(tmp_path, "flat/Ann_Lee_hw.ipynb", "flat/Bob_Ray_hw.ipynb")
    groups = roster.group_submissions(paths, r)
    assert len(groups) == 2
    tags = [i["tag"] for i, _ in groups]
    assert len(set(tags)) == 2 and all("/" not in t for t in tags)


def test_shared_login_rows_get_unique_tags(tmp_path):
    ws = make_roster_sheet([("Ann", "Lee", 1, "abc@u.edu"), ("Bob", "Ray", 2, "abc@v.edu")])
    r = roster.read_roster(ws, GB)
    groups = roster.group_submissions(_touch(tmp_path, "f/Ann_Lee_hw.ipynb", "f/Bob_Ray_hw.ipynb"), r)
    assert sorted(i["row"] for i, _ in groups) == [3, 4]
    assert len({i["tag"] for i, _ in groups}) == 2


def test_unmatched_flat_files_split_with_unique_tags(tmp_path):
    paths = _touch(tmp_path, "flat/a.ipynb", "flat/b.ipynb", "flat/c.ipynb")
    groups = roster.group_submissions(paths, _roster())
    assert len(groups) == 3 and all(len(f) == 1 for _, f in groups)
    assert len({i["tag"] for i, _ in groups}) == 3


def test_same_named_unmatched_folders_get_unique_tags(tmp_path):
    paths = _touch(tmp_path, "s1/mystery/a.ipynb", "s2/mystery/a.ipynb")
    groups = roster.group_submissions(paths, _roster())
    assert len(groups) == 2 and len({i["tag"] for i, _ in groups}) == 2


def test_flat_folder_mixed_students_split(tmp_path):
    paths = _touch(tmp_path, "flat/Jane_Doe_31234_HW.ipynb", "flat/Jane_Doe_31234_HW.docx",
                   "flat/Ayse_Celik_hw.ipynb", "flat/zzz.ipynb")
    groups = roster.group_submissions(paths, _roster())
    by_row = {i["row"]: sorted(f.name for f in fs) for i, fs in groups}
    assert by_row[4] == ["Jane_Doe_31234_HW.docx", "Jane_Doe_31234_HW.ipynb"]
    assert by_row[5] == ["Ayse_Celik_hw.ipynb"] and by_row[None] == ["zzz.ipynb"]
    assert len(groups) == 3


def test_matched_folder_keeps_unmatched_docx(tmp_path):
    paths = _touch(tmp_path, "Ada B_(ada.byron)_1 f/HW.ipynb", "Ada B_(ada.byron)_1 f/report.docx")
    (ident, files), = roster.group_submissions(paths, _roster())
    assert ident["row"] == 3 and len(files) == 2


def test_tag_is_filename_safe(tmp_path):
    (ident, _), = roster.group_submissions(_touch(tmp_path, "we ird:/a/b.ipynb".replace("/a", "")), _roster())
    assert all(c.isalnum() or c in "._-" for c in ident["tag"])


def test_unmatched_files_in_shared_folder_use_file_stem(tmp_path):
    paths = _touch(tmp_path, "sub/Alpha_00000_HW.ipynb", "sub/Beta_00001_HW.ipynb")
    groups = roster.group_submissions(paths, _roster())
    assert sorted(i["tag"] for i, _ in groups) == ["Alpha_00000_HW", "Beta_00001_HW"]
    assert sorted(i["name"] for i, _ in groups) == ["Alpha_00000_HW", "Beta_00001_HW"]
