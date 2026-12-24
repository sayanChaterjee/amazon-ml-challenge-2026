"""Kaggle job body: run the test files that were written to /tmp/src (for tests that need torch)."""
import glob
import subprocess
import sys

r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", *glob.glob("/tmp/src/test_*.py")], capture_output=True, text=True)
print(r.stdout[-6000:], r.stderr[-2000:])
assert r.returncode == 0 and "skipped" not in r.stdout, "tests failed or were skipped"
