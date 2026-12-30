# Contributing

## Every piece of work has an issue

This applies to features, bugs and all other work, whether a person or an AI assistant does it.

1. **Before you start,** look for an [issue](https://github.com/RatlingHitman136/hrisim/issues) or a card on the board that describes the work. If there is none, create an issue. A card that is only a draft becomes an issue.
2. **Describe it** in the issue: what is wrong or missing, what should be true at the end, and how that will be checked.
3. **Move it to "In progress"** on the board when you start.
4. **When it is finished,** write in the issue what was done, in which commits, how it was checked, and what was not checked. Then close it and move it to "Done".

Work that is built but still has to be checked on a GPU waits in "Check on GPU" until then.

The board is the GitHub Project "Backlog HRISIM". It is private, but issues are public: leave out personal data, passwords and anything else that not everyone may read.

## With the `gh` command

```sh
gh issue list --state all --search "words"                      # is there an issue already?
gh project item-list 3 --owner RatlingHitman136 --limit 200     # or a card?
gh issue create --title "..." --body "..." --project "Backlog HRISIM"
gh issue close <number> --comment "What was done and checked"
```

The status is easiest to change on the board itself. `gh project item-edit` can do it too.
