#!/usr/bin/env python3
"""Backdated commit pipeline for Soft-Computing-Systems-Daily-Applications.

Standard library only. Run from the extracted repository root:

    python backdate_commit_pipeline.py

It creates commits dated 2026-01-01 .. 2026-01-31 (Day-01 .. Day-31) with realistic IST
timestamps (09:15:00 - 22:45:00 +05:30), then reminds you to add a remote and push.
"""
import json
import os
import random
import subprocess
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
META = json.loads((ROOT / "repo_metadata.json").read_text(encoding="utf-8"))
START = date(2026, 1, 1)
TZ = "+05:30"
T_FIRST, T_LAST = 9 * 3600 + 15 * 60, 22 * 3600 + 45 * 60      # seconds from midnight


def git(*args, env=None, check=True):
    return subprocess.run(["git", *args], cwd=ROOT, env=env, capture_output=True, text=True, check=check)


def ensure_repo():
    if not (ROOT / ".git").exists():
        git("init")
        print("Initialised a new git repository.")
    has_commits = git("rev-parse", "--verify", "HEAD", check=False).returncode == 0
    current = git("branch", "--show-current", check=False).stdout.strip()
    if not has_commits:
        git("symbolic-ref", "HEAD", "refs/heads/main")
    elif current != "main":
        if git("checkout", "main", check=False).returncode != 0:
            git("checkout", "-b", "main")
    print("Active branch: main")


def identity_env():
    env = os.environ.copy()
    name = git("config", "user.name", check=False).stdout.strip()
    email = git("config", "user.email", check=False).stdout.strip()
    if not name:
        env["GIT_AUTHOR_NAME"] = env["GIT_COMMITTER_NAME"] = META["author"]["name"]
    if not email:
        fallback = META["author"].get("email") or "noreply@users.noreply.github.com"
        env["GIT_AUTHOR_EMAIL"] = env["GIT_COMMITTER_EMAIL"] = fallback
    return env


def ask_int(prompt):
    while True:
        try:
            return int(input(prompt).strip())
        except ValueError:
            print("  Please enter a whole number.")


def read_limits():
    while True:
        lo = ask_int("Enter minimum commits per day (e.g., 1): ")
        hi = ask_int("Enter maximum commits per day (e.g., 8): ")
        if 1 <= lo <= hi:
            return lo, hi
        print("  Invalid: need 1 <= min <= max. Try again.")


def split_chunks(items, n):
    """Split items into n contiguous, non-empty chunks (requires n <= len(items))."""
    base, extra = divmod(len(items), n)
    out, i = [], 0
    for k in range(n):
        size = base + (1 if k < extra else 0)
        out.append(items[i:i + size])
        i += size
    return out


def random_times(n):
    secs = sorted(random.sample(range(T_FIRST, T_LAST + 1), n))
    return [f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}" for s in secs]


def pick_messages(messages, n):
    pool = random.sample(messages, min(n, len(messages)))
    k = 2
    while len(pool) < n:                       # more commits than messages: add numbered follow-ups
        pool.append(f"{random.choice(messages)} (follow-up {k})")
        k += 1
    return pool[:n]


def append_changelog(day_dir, text):
    path = ROOT / day_dir / "CHANGELOG.md"
    if not path.exists():
        path.write_text(f"# {day_dir} changelog\n\n", encoding="utf-8")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"- {text}\n")
    return f"{day_dir}/CHANGELOG.md"


def commit(message, when, env):
    e = env.copy()
    e["GIT_AUTHOR_DATE"] = e["GIT_COMMITTER_DATE"] = when
    git("commit", "-m", message, env=e)


def main():
    ensure_repo()
    env = identity_env()
    lo, hi = read_limits()
    random.seed()
    summary = []
    for entry in META["manifest"]:
        day_dir, iso = entry["folder"], entry["date"]
        files = [f for f in entry["files"] if (ROOT / f).exists()]
        messages = json.loads((ROOT / day_dir / "metadata.json").read_text(encoding="utf-8"))["commit_messages"]
        n = random.randint(lo, hi)
        times = random_times(n)
        msgs = pick_messages(messages, n)
        groups = split_chunks(files, n) if n <= len(files) else [[f] for f in files]
        made = 0
        for k in range(n):
            paths = groups[k] if k < len(groups) else []
            if paths:
                git("add", "--", *paths)
            if not paths or git("diff", "--cached", "--quiet", check=False).returncode == 0:
                paths = [append_changelog(day_dir, f"{iso} {times[k]} - {msgs[k]}")]
                git("add", "--", *paths)
            commit(msgs[k], f"{iso}T{times[k]}{TZ}", env)
            made += 1
        summary.append((day_dir, iso, made))
        print(f"{day_dir}  {iso}  {made} commit(s)")
    print("\n" + "=" * 46)
    print(f"{'Folder':<8} {'Date':<12} {'Commits':>8}")
    print("-" * 46)
    for d, iso, c in summary:
        print(f"{d:<8} {iso:<12} {c:>8}")
    print("-" * 46)
    print(f"{'TOTAL':<21} {sum(c for _, _, c in summary):>8}")
    print("=" * 46)
    print("\nNext steps:")
    print("  git remote add origin https://github.com/<your-username>/Soft-Computing-Systems-Daily-Applications.git")
    print("  git push -u origin main")


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as exc:
        sys.exit(f"git failed: {' '.join(exc.cmd)}\n{exc.stderr}")
