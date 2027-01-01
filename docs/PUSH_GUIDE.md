# Pushing this repository to GitHub

**For:** Group 7 | **Owner:** Member 6

The repository is already initialised with a first commit on `main`. These are
the remaining steps to get it onto GitHub and to let the group work in it
without standing on each other's toes.

---

## 1. Create the empty repository on GitHub

On github.com: **New repository**.

- Name: `group7-news-classifier`
- Visibility: **Public** (required for free Streamlit Community Cloud)
- **Do not** tick "Add a README", ".gitignore" or "Choose a license"

Adding any of those creates a commit on GitHub that our local history does not
have, and the first push is then rejected. An empty repository is what we want.

---

## 2. Push

Replace `your-username` and run from the project root:

```bash
git remote add origin https://github.com/your-username/group7-news-classifier.git
git push -u origin main
```

If GitHub asks for a password, it wants a **personal access token**, not your
account password. Create one at **Settings → Developer settings → Personal
access tokens → Tokens (classic)** with the `repo` scope, and paste that as the
password.

---

## 3. Check what was pushed

```bash
git ls-files | wc -l        # around 15 files
du -sh .git                 # a few hundred KB, not hundreds of MB
```

If `.git` is large, the model was committed by mistake. Stop and fix it before
anyone else clones — see the troubleshooting note at the bottom.

On GitHub, confirm that **`models/` contains only `README.md` and `.gitkeep`**.

---

## 4. Add the group as collaborators

**Settings → Collaborators → Add people**, for all five other members. They
then clone with:

```bash
git clone https://github.com/your-username/group7-news-classifier.git
cd group7-news-classifier
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The application runs immediately on the placeholder backend, so nobody is
blocked waiting for the model.

---

## 5. How to work together without conflicts

Keep `main` always working, since Community Cloud deploys from it. Everyone
else works on a branch and opens a pull request.

```bash
git checkout main
git pull                              # always start from current main
git checkout -b member4-training      # your own branch
# ... make changes ...
git add -A
git commit -m "Add model saving to training notebook"
git push -u origin member4-training
```

Then open a pull request on GitHub and ask Member 6 to review it, since
integration is Member 6's responsibility.

Suggested branch names:

| Member | Branch | Touches |
|---|---|---|
| 1 | `member1-architecture` | `docs/deliverables/` |
| 2 | `member2-attention` | `docs/deliverables/` |
| 3 | `member3-dataset` | `notebooks/` |
| 4 | `member4-training` | `notebooks/` |
| 5 | `member5-evaluation` | `notebooks/` |
| 6 | `member6-app` | `app/`, `tests/`, `docs/` |

Because members mostly own separate folders, conflicts should be rare. The one
real risk is notebooks.

---

## Notebooks and merge conflicts

Notebooks are JSON containing cell outputs, so two people editing the same
notebook produces a conflict that is painful to resolve by hand. Two rules
avoid it:

1. **One owner per notebook.** Only the owning member commits changes to it.
2. **Clear outputs before committing** if a notebook has changed a lot:
   *Edit → Clear All Outputs* in Jupyter, or
   `jupyter nbconvert --clear-output --inplace notebooks/thefile.ipynb`.

If a notebook conflict happens anyway, the quickest fix is usually to take one
side whole rather than merge line by line:

```bash
git checkout --theirs notebooks/thefile.ipynb   # keep the incoming version
git add notebooks/thefile.ipynb
```

---

## If the model was committed by accident

The push will fail, or succeed and leave a repository too large to clone.
Remove it from history before anyone pulls:

```bash
git rm -r --cached models/distilbert-agnews
git commit -m "Remove model weights from version control"
```

If it is already in an earlier commit, the history has to be rewritten, which
is disruptive for everyone. On a project this size the fastest route is usually
to delete the GitHub repository, confirm `.gitignore` still lists `models/*`,
and push a fresh history.
