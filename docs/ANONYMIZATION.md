# Anonymization Notes

Removed from this artifact:

- server usernames, hostnames, IP addresses, ports, and passwords
- provider API keys and local endpoint secrets
- local absolute paths from the development machine and remote server
- generated logs, PID files, model checkpoints, vector-store workspaces, and result caches
- non-essential experiment bookkeeping files

Reviewer-facing scripts use relative paths rooted at the repository directory where possible. If a script still contains a placeholder such as `<MODEL_NAME>` or `<EMBEDDING_MODEL_PATH>`, replace it with the reviewer environment's value.
