"""The publication guard must inspect archives as well as Git paths."""
import importlib.util
import io
from pathlib import Path
import sys
import zipfile


def publication_module():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location("publication_check", scripts / "check_publication.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(scripts))


def archive_bytes(entries):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        for name, content in entries.items():
            archive.writestr(name, content)
    return data.getvalue()


def test_ignored_local_files_are_rejected_even_if_tracked():
    check = publication_module()
    for name in [".runtime/database.json", "work/correspondence.txt", ".codex/history.json", ".env", "data/postgres/base/1"]:
        assert check.path_problem(name)
    assert check.path_problem(".env.example") is None
    assert check.path_problem("artifacts/models/flywire-11.zip") is None


def test_local_files_are_found_in_nested_archives():
    check = publication_module()
    inner = archive_bytes({".runtime/database.json": "{}"})
    outer = archive_bytes({"flyindex/models.zip": inner})
    findings = check.audit_bytes(outer, "project.zip")
    assert any("database.json" in path and reason == "local or private file" for path, reason in findings)


def test_credentials_are_reported_without_printing_the_value():
    check = publication_module()
    token = "ghp_" + "a" * 36
    findings = check.audit_bytes(token.encode(), "config.txt")
    assert findings == [("config.txt", "GitHub token")]
    assert token not in str(findings)


def test_trained_model_archives_and_pinned_vendor_source_are_allowed():
    check = publication_module()
    model = archive_bytes({"data": "{}", "policy.pth": b"weights", "_stable_baselines3_version": "2.9.2"})
    bundle = archive_bytes({"artifacts/models/model.zip": model, "data/vendor/hyrise/LICENSE": "MIT"})
    assert check.audit_bytes(bundle, "research.zip") == []


def test_archive_traversal_and_corruption_are_rejected():
    check = publication_module()
    data = archive_bytes({"../credentials.txt": "private"})
    assert any(reason == "unsafe path" for _, reason in check.audit_bytes(data, "project.zip"))
    assert check.audit_bytes(b"broken", "model.zip") == [("model.zip", "unreadable archive: BadZipFile")]
