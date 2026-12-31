# Desktop hands-on check

Use a build of `main` the way a user would, before a release is proposed. Unit
tests and golden flows do not replace this: on 2026-12-31 it found a freeze that
had shipped since August, in the first Chinese prompt that asked for a web page.

## Prepare an isolated copy

1. Build the app from an exact commit in its own worktree and note the commit.
2. Make an isolated copy:
   `apps/rapid-mac/scripts/dogfood-isolate.sh "<built app>" <empty folder>`.
   It gets its own preferences, home folder and port.
3. Start it with the `launch.sh` in that folder, not with `open`.

To try a small fix without a full rebuild, replace only
`Contents/MacOS/Rapid` in the isolated copy. The plain build output cannot find
its frameworks, so then run:

```bash
install_name_tool -add_rpath @executable_path/../Frameworks "<app>/Contents/MacOS/Rapid"
codesign -f -s - --preserve-metadata=entitlements,identifier "<app>/Contents/MacOS/Rapid"
codesign -f -s - --preserve-metadata=entitlements,identifier "<app>"
```

Never ship such a copy.

## What to try

| Area | Do this | Look for |
| --- | --- | --- |
| First run | Start with an empty home folder, pick a model, chat | Time to window and to first answer |
| Web pages | Ask for a small page, then for one with a bug | The error is shown, "Ask for a fix" repairs it, both versions stay |
| Other languages | Ask in Chinese for a page with Chinese text, including words that start with `一`, `①` or `½` | The window keeps responding and the reply is saved |
| Voice conversation | Two or three turns, then a request that opens a web page | Every wait for the user is spoken, not only shown |
| Read aloud | Start, stop, switch chats while it speaks | Speech stops with the chat |
| Images | Make one, then another with the same prompt | A different picture, and the draft text is untouched |
| Quit and reopen | Quit normally, reopen | No engine process remains and the last model comes back |

Compare anything odd with the last release before calling it a regression. Run
the same request at least 20 times on both when the model's answers vary.

## If the window stops responding

Do not quit it first. Capture the reason:

```bash
sample <pid> 5 -file hang.txt
```

If every sample is under the same function of ours, take two more samples. The
same function each time means a loop, not a slow step.

## Clean up

Quit the copy, delete its folder, and run
`defaults delete com.rapidmlx.rapid.dogfood-<id>` for that copy only.
