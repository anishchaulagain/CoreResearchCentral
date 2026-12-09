# Security and personal data

This repository must not contain secrets, such as API tokens or notebook session URLs. It must also not contain
personal data, such as résumé text, names, e-mail addresses or phone numbers from the datasets.

If you find either, please report it **privately**, not in a public issue. Use **Security → Report a vulnerability**
on the repository page (GitHub private vulnerability reporting). Include the file path and the commit.

When a report is confirmed:
1. Any exposed token is revoked immediately.
2. The content is removed from the history with `git filter-repo`, and the change is force-pushed.
3. GitHub Support is asked to purge cached views.
