"""Build the downloadable project ZIP from Git-visible working tree files."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "flyindex.zip"
CHECKSUM = ROOT / "flyindex.zip.sha256"


def project_files() -> list[Path]:
    """Include tracked and new files, respecting .gitignore for new files."""
    try:
        result = subprocess.run(
            ["git", "-c", f"safe.directory={ROOT.as_posix()}", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=ROOT,
            check=True,
            capture_output=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        reason = exc.stderr.decode("utf-8", errors="replace").strip() if isinstance(exc, subprocess.CalledProcessError) else str(exc)
        raise SystemExit("Cannot list publication files with Git: " + reason) from exc

    excluded = {ARCHIVE.name, CHECKSUM.name}
    names = {name.decode("utf-8") for name in result.stdout.split(b"\0") if name}
    files = []
    for name in sorted(names):
        path = ROOT / name
        if name in excluded or not path.is_file():
            continue
        if path.is_symlink() or not path.resolve().is_relative_to(ROOT):
            raise SystemExit(f"Cannot package a link or a file outside the project: {name}")
        files.append(path)
    if not files:
        raise SystemExit("No project files found.")
    return files


def main() -> None:
    from check_publication import audit_files, research_integrity

    files = project_files()
    findings = audit_files(files) + research_integrity()
    if findings:
        for name, reason in findings:
            print(f"{name}: {reason}")
        raise SystemExit("Publication checks failed; the previous archive was preserved.")
    temporary = ROOT / ".tmp"
    temporary.mkdir(exist_ok=True)
    # Keep the previous archive until the replacement has been validated.
    with tempfile.TemporaryDirectory(prefix="package-", dir=temporary) as folder:
        staged = Path(folder) / ARCHIVE.name
        with zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
            for path in files:
                name = "flyindex/" + path.relative_to(ROOT).as_posix()
                # Fixed metadata makes unchanged contents produce identical ZIPs.
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                with path.open("rb") as source, archive.open(info, "w") as target:
                    shutil.copyfileobj(source, target)
        with zipfile.ZipFile(staged) as archive:
            bad_file = archive.testzip()
            if bad_file:
                raise SystemExit(f"ZIP integrity check failed: {bad_file}")
        with staged.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        staged.replace(ARCHIVE)
        CHECKSUM.write_text(f"{digest}  {ARCHIVE.name}\n", encoding="ascii", newline="\n")
    print(f"Created {ARCHIVE.name}: {len(files)} files, {ARCHIVE.stat().st_size / 2**20:.2f} MiB")
    print(f"SHA-256: {digest}")


if __name__ == "__main__":
    main()
