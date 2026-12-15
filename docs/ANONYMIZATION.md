# Historical Anonymization and Data-Handling Notes

Removed from this artifact:

- server usernames, hostnames, IP addresses, ports, and passwords
- provider API keys and local endpoint secrets
- local absolute paths from the development machine and remote server
- generated logs, PID files, model checkpoints, vector-store workspaces, and result caches
- non-essential experiment bookkeeping files

Reviewer-facing scripts use relative paths rooted at the repository directory where possible. If a script still contains a placeholder such as `<MODEL_NAME>` or `<EMBEDDING_MODEL_PATH>`, replace it with the reviewer environment's value.

The recovered MetaQA scientific files are an explicit exception to path
anonymization: their old machine-local path defaults are preserved to retain
the original source hashes. The new portable launchers override those defaults.
No new credential file, generated prediction, graph workspace, or private
service endpoint is added by the restoration. This document describes the
historical cleaning boundary, not a guarantee that every preserved historical
string has been rewritten for anonymity.
