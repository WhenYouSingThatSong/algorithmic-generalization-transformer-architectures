"""No job may start until the operator releases the reviewed revision."""
from hashlib import sha256


def fingerprint(root):
    digest = sha256()
    for path in sorted(root.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def require_release(root):
    if not __debug__ or (root / "PAUSE").exists():
        raise SystemExit("paused or checks disabled")
    receipt = root / "AUDIT_RELEASE"
    if not receipt.is_file() or receipt.read_text().strip() != fingerprint(root):
        raise SystemExit("D2/D3 awaiting review and explicit release for this code")
