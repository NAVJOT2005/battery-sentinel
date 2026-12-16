# Publish to GitHub and run CI

The repository is local. CI has not run yet: it runs on the first push.

## Before the push

Check that no secret or local data file is tracked:

```bash
git ls-files | grep -E '^\.env$|\.db$|\.pt$|\.sqlite$|\.onnx$|\.mp4$' || echo "no secrets tracked"
git status --short
```

`.env` is gitignored and holds local keys. Never commit it. Keys pasted into a
chat earlier must be rotated before use.

## Push

1. Create an empty public repository named `battery-sentinel` under your GitHub
   account or organisation. Do not add a README, licence or .gitignore.
2. Add the remote and push (replace `OWNER`):

```bash
git remote add origin https://github.com/OWNER/battery-sentinel.git
git branch -M main
git push -u origin main
```

If GitHub CLI is installed, steps 1 and 2 become:

```bash
gh repo create battery-sentinel --public --source=. --remote=origin --push
```

## What CI runs

`.github/workflows/ci.yml` runs on `ubuntu-latest` and `windows-latest` with
Python 3.11:

1. install `requirements.lock` and the package (`pip install -e . --no-deps`)
2. `python -m ruff check .`
3. `python -m ruff format --check .`
4. `python -m pytest`

CI installs the light dependency set only. It has no camera, no model weights,
no vision extra and no network calls to providers. Verifier tests use fake
providers and recorded fixtures only.

## After the push

Open the **Actions** tab and wait for `ci`. Copy the result (both operating
systems) into the review message. If a job fails, send the failing step and
the error text.
