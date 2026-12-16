# Publish to GitHub

The repository is local. Create the remote yourself so CI runs before P1 review.

1. Create an empty public repository named `battery-sentinel` under your GitHub
   account or organisation. Do not add a README, licence or .gitignore.
2. Add the remote and push (replace `OWNER`):

```bash
git remote add origin https://github.com/OWNER/battery-sentinel.git
git branch -M main
git push -u origin main
```

3. Open the **Actions** tab and wait for `ci`. It runs `ruff check`,
`ruff format --check` and `pytest` on Ubuntu and Windows with Python 3.11.
4. Copy the workflow result into the P1 review.

If GitHub CLI is installed, steps 1 and 2 become:

```bash
gh repo create battery-sentinel --public --source=. --remote=origin --push
```

Before the push, check that no secret is tracked:

```bash
git ls-files | grep -E '^\.env$|\.db$|\.pt$|\.sqlite$' || echo "no secrets tracked"
```
