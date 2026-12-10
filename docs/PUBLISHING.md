# Publishing checklist

The repository is ready to push. Before making it public under your own account:

## 1. Put your name on the history (once, before the first push)
**Done on 2026-12-10.** Every commit except the first one (`12f1636`, v1, kept as Wesam's) is authored by
`Huthaifa Foudeh <90150953+huthaifa-foudeh@users.noreply.github.com>`, the `v2.0` tag was moved to the rewritten
commit, all branches were force-pushed, and the `package.xml` maintainers carry the same name. A bundle of the history
before the rewrite is in `~/my_bot_rl_history_before_reauthor_2026-12-10.bundle` on Saad.

The script used to be the way to do it (it rewrites every commit, the first one too):
```bash
tools/repo/set_git_author.sh "Your Full Name" "you@users.noreply.github.com"
git commit -am "Set package maintainer"
```
This rewrites every commit and tag, and also fills in `<maintainer>` in the three `package.xml` files.
(Your GitHub noreply address is under GitHub → Settings → Emails.)

## 2. Get the repo onto your account
The repo currently lives as a **private** repo on a friend's account, with the weights already attached as Releases.
Easiest: ask them to **transfer** it to you (GitHub → Settings → Danger Zone → Transfer ownership). That keeps the
history, tags and releases. After the transfer, run step 1 on a fresh clone and `git push --force --tags`.

Or create your own repo from a clone:
```bash
gh repo create my_bot_rl --private --source . --remote origin   # or --public
git push -u origin main --tags
```

## 3. Upload the model weights as a Release (skip if transferred)
Weights are too big for git (see [CHECKPOINTS.md](CHECKPOINTS.md)). Minimum set:
- `best_actor.pt` (v2 latest), `phase7_passed_50pct.pt` (v2 graduated phase 7)
- `flagship_actor.pt` (v1 flagship, for the `v1.0` tag)

```bash
gh release create v2.0 --title "v2.0 — Perlin-maze 8-phase curriculum" \
    --notes "Model weights. Put them in ros2_ws/src/my_bot_rl/checkpoints/." \
    path/to/v2/best_actor.pt path/to/v2/phase7_passed_50pct.pt
gh release create v1.0 --title "v1.0 — flat-terrain 5-phase (flagship Ep 860)" \
    --notes "v1 flagship actor (88 % real-time eval)." path/to/v1/flagship_actor.pt
```
Then put the release download links in `docs/CHECKPOINTS.md`.
The full archives (all checkpoints + replay buffers, 2–3.4 GB each) are better kept on Google Drive.

## 4. Optional polish
- Add a GIF/screenshot of the robot in Gazebo at the top of `README.md` (e.g. `docs/media/demo.gif`).
- Add your university, supervisor and team names to the README.
- Confirm the license (Apache-2.0 matches the `package.xml` files and the base template).
- Remove `tools/legacy_v1/` if you only want to show v2 (it stays reachable through the `v1.0` tag).
