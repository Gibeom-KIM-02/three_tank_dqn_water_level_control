# GitHub Upload Commands

After creating an empty GitHub repository, run these commands from this project folder.

Replace `<YOUR_GITHUB_ID>` and `<REPO_NAME>` with your own values.

```bash
git init
git add .
git commit -m "Initial commit: three-tank DQN controller"
git branch -M main
git remote add origin https://github.com/<YOUR_GITHUB_ID>/<REPO_NAME>.git
git push -u origin main
```

If the remote repository already contains a README or license file, use:

```bash
git pull origin main --allow-unrelated-histories
git push -u origin main
```
