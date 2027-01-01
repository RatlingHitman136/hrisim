# Contributing

## Every piece of work has an issue

This applies to features, bugs and all other work, whether a person or an AI assistant does it.

1. **Before you start,** look for an [issue](https://github.com/RatlingHitman136/hrisim/issues) or a card on the board that describes the work. If there is none, create an issue. A card that is only a draft becomes an issue.
2. **Describe it** in the issue: what is wrong or missing, what should be true at the end, and how that will be checked.
3. **Move it to "In progress"** on the board when you start.
4. **When it is finished,** write in the issue what was done, in which commits, how it was checked, and what was not checked. Then close it and move it to "Done".

A draft card stays in "Ideas". Once it is an issue with a goal and "Done when", it moves to "Defined", and to "Next" when it is chosen.

Work that is built but still has to be checked on a GPU waits in "Check on GPU" until then.

The board is the GitHub Project "Backlog HRISIM". It is private, but issues are public: leave out personal data, passwords and anything else that not everyone may read.

## Epics

An epic is a large goal that takes several pieces of work. It is an issue with the label `epic` and a title that starts with "Epic:". It has the problem, the goal, the idea, what to watch out for and "Done when". "Blocked by" shows which epics have to come first.

**Don't split an epic in advance.** Add sub-issues only once it is being worked on, and only those that are needed. Early plans change with what the first steps show.

| Sub-issue | What it is for | Finished when |
| --- | --- | --- |
| `Research: ...` | Answer an open question, or try something small | The answer and its sources or measurements are in the issue |
| `Implementation: ...` | Code, its automatic tests and its documentation | The tests pass |
| `Testing: ...` | Checks beyond the automatic tests, such as whole runs | The results are in the issue |
| `GPU testing: ...` | Speed, memory and full-size runs on a GPU | The measurements are in the issue |

- **Small epics may need only one or two of them,** large ones several of the same kind.
- **A draft card that an epic covers** is removed. Copy its text into a comment on the epic first.
- **A sub-issue follows the rules above.** One for GPU testing waits in "Check on GPU" until a GPU is available.
- **The epic** is "In progress" from its first sub-issue on. Close it when every point under "Done when" is checked or has an issue of its own.

## With the `gh` command

```sh
gh issue list --state all --search "words"                      # is there an issue already?
gh project item-list 3 --owner RatlingHitman136 --limit 200     # or a card?
gh issue create --title "..." --body "..." --project "Backlog HRISIM"
gh issue close <number> --comment "What was done and checked"

gh issue list --label epic                                      # all epics
gh issue create --title "Epic: ..." --body "..." --label epic --project "Backlog HRISIM"
gh issue create --title "Research: ..." --body "..." --parent <epic> --project "Backlog HRISIM"
gh issue edit <epic> --add-blocked-by <other epic>
```

The status is easiest to change on the board itself. `gh project item-edit` can do it too.
