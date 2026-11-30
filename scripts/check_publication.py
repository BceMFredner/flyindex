"""Check Git-visible files and archives without loading serialized models."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import zipfile

from package import ARCHIVE, CHECKSUM, ROOT, project_files

PRIVATE_PARTS = {
    ".git", ".venv", ".runtime", ".cache", ".tmp", "work", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".agents", ".codex",
    ".claude", ".aws", ".ssh", ".idea", ".vscode",
}
ARCHIVE_SUFFIXES = {".zip", ".npz", ".docx"}
MAX_FILE_BYTES = 100 * 2**20
SECRET_PATTERNS = {
    "private key": rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    "AWS access key": rb"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b",
    "GitHub token": rb"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b",
    "service token": rb"\b(?:xox[baprs]-[A-Za-z0-9-]{20,}|sk-(?:proj-)?[A-Za-z0-9_-]{32,})\b",
    "credential in connection URL": rb"postgres(?:ql)?://[^\s:/\"']+:[^\s@/\"']+@",
    "literal credential": rb'''(?i)["'](?:password|passwd|api_key|access_token)["']\s*[:=]\s*["'][^"'\r\n]{8,}["']''',
    "personal home path": rb"(?i)(?:[A-Z]:[\\/]+Users[\\/]+[^\\/\s\"']+|" + rb"/home/" + rb"[^/\s]+/)",
}


def path_problem(name: str) -> str | None:
    normalized = name.replace("\\", "/")
    parts = PurePosixPath(normalized).parts
    if not parts or normalized.startswith("/") or ".." in parts or ":" in parts[0]:
        return "unsafe path"
    if parts[0] == "flyindex":
        parts = parts[1:]
    if not parts:
        return None
    if PRIVATE_PARTS.intersection(p.casefold() for p in parts):
        return "local or private file"
    leaf = parts[-1].casefold()
    if leaf.startswith(".env") and leaf != ".env.example":
        return "environment credentials"
    if leaf.startswith("~$") or leaf.endswith((".log", ".tmp", ".part", ".partial.csv", ".pem", ".key", ".pyc")):
        return "temporary file or credentials"
    if len(parts) > 1 and parts[0] == "data" and parts[:3] != ("data", "vendor", "hyrise"):
        return "local database or downloaded data"
    return None


def audit_bytes(data: bytes, name: str, depth: int = 0) -> list[tuple[str, str]]:
    findings = []
    if len(data) > MAX_FILE_BYTES:
        return [(name, "file exceeds 100 MiB")]
    for label, pattern in SECRET_PATTERNS.items():
        if re.search(pattern, data):
            findings.append((name, label))
    if Path(name).suffix.lower() in ARCHIVE_SUFFIXES:
        if depth >= 4:
            return findings + [(name, "too many nested archives")]
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                members = archive.infolist()
                if sum(member.file_size for member in members) > 300 * 2**20:
                    return findings + [(name, "archive expands beyond 300 MiB")]
                seen = set()
                for member in members:
                    location = name + "!" + member.filename
                    if member.filename in seen:
                        findings.append((location, "duplicate archive member"))
                    seen.add(member.filename)
                    problem = path_problem(member.filename)
                    if problem:
                        findings.append((location, problem))
                    elif not member.is_dir():
                        if member.file_size > MAX_FILE_BYTES:
                            findings.append((location, "archive member exceeds 100 MiB"))
                        else:
                            findings.extend(audit_bytes(archive.read(member), location, depth + 1))
        except (zipfile.BadZipFile, RuntimeError, OSError) as exc:
            findings.append((name, "unreadable archive: " + type(exc).__name__))
    return findings


def audit_files(files: list[Path]) -> list[tuple[str, str]]:
    findings = []
    for path in files:
        name = path.relative_to(ROOT).as_posix()
        problem = path_problem(name)
        if problem:
            findings.append((name, problem))
            continue
        try:
            findings.extend(audit_bytes(path.read_bytes(), name))
        except OSError as exc:
            findings.append((name, "unreadable file: " + type(exc).__name__))
    return findings


def research_integrity() -> list[tuple[str, str]]:
    """Verify the frozen data and the code snapshot used for those measurements."""
    folder = ROOT / "artifacts/research_v2"
    checksums = folder / "checksums.json"
    bundle = ROOT / "artifacts/research_v2_bundle.zip"
    if not checksums.is_file():
        return []
    findings = []
    for entry in json.loads(checksums.read_text(encoding="utf-8")):
        path = folder / entry["path"]
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != entry["sha256"]:
            findings.append(("artifacts/research_v2/" + entry["path"], "research checksum mismatch"))
    if not bundle.is_file():
        return findings + [("artifacts/research_v2_bundle.zip", "missing experiment snapshot")]
    digest = hashlib.sha256(bundle.read_bytes()).hexdigest()
    saved = bundle.with_suffix(".zip.sha256")
    if not saved.is_file() or saved.read_text().split()[0] != digest:
        findings.append((bundle.name, "experiment archive checksum mismatch"))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(bundle) as archive:
        for name, expected in manifest["source_code_sha256"].items():
            if name not in archive.namelist() or hashlib.sha256(archive.read(name)).hexdigest() != expected:
                findings.append((bundle.name + "!" + name, "experiment code snapshot mismatch"))
    return findings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", action="store_true", help="Also check the downloadable project ZIP and its checksum")
    args = parser.parse_args()
    files = project_files()
    findings = audit_files(files) + research_integrity()
    if args.archive:
        if not ARCHIVE.is_file() or not CHECKSUM.is_file():
            findings.append((ARCHIVE.name, "missing project archive or checksum"))
        else:
            try:
                archive_data = ARCHIVE.read_bytes()
                expected_digest = CHECKSUM.read_text().split()[0]
            except OSError as exc:
                findings.append((ARCHIVE.name, "unreadable archive or checksum: " + type(exc).__name__))
            else:
                findings.extend(audit_bytes(archive_data, ARCHIVE.name))
                if hashlib.sha256(archive_data).hexdigest() != expected_digest:
                    findings.append((ARCHIVE.name, "project archive checksum mismatch"))
                if zipfile.is_zipfile(io.BytesIO(archive_data)):
                    with zipfile.ZipFile(io.BytesIO(archive_data)) as archive:
                        expected = {"flyindex/" + p.relative_to(ROOT).as_posix(): p for p in files}
                        if set(archive.namelist()) != set(expected):
                            findings.append((ARCHIVE.name, "archive file list differs from publication files"))
                        else:
                            for name, path in expected.items():
                                if archive.read(name) != path.read_bytes():
                                    findings.append((name, "archive contains an outdated file"))
    print(json.dumps({"files_checked": len(files), "findings": findings}, ensure_ascii=False, indent=2))
    if findings:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
