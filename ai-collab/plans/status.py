"""Read each plan's live local worktree, including uncommitted status updates."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CENTRAL = "research/cross-round-information-contract"
CARDS = {CENTRAL: "QUEUE.md", **{
    f"research/plan-{number:03d}": f"PLAN-{number:03d}.md" for number in (15, 16, 17)
}}


def worktrees():
    data = subprocess.check_output(
        ["git", "-C", str(ROOT), "worktree", "list", "--porcelain", "-z"]
    ).decode("utf-8")
    for record in data.split("\0\0"):
        fields = dict(line.split(" ", 1) for line in record.split("\0") if " " in line)
        if "branch" in fields:
            yield fields["branch"].removeprefix("refs/heads/"), fields


def main():
    trees = dict(worktrees())
    ok = True
    for branch, card in CARDS.items():
        print(f"\n=== {branch} ===")
        if branch not in trees:
            print("未找到对应工作区，未读取其他副本。")
            ok = False
            continue
        tree = trees[branch]
        path = Path(tree["worktree"])
        print(path, tree["HEAD"][:10], "← 当前脚本所在目录" if path.resolve() == ROOT else "")
        folder = path / "ai-collab" / "plans"
        try:
            for line in (folder / card).read_text(encoding="utf-8-sig").splitlines():
                if not line.startswith("["):
                    print(line)
        except OSError as exc:
            print(f"无法读取进度页 {exc}")
            ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
