# Anonymization Audit Scope

The submission directory excludes:

- author names, affiliations, email addresses, and repository identities;
- local usernames and absolute workstation paths;
- server addresses, ports, passwords, and experiment-registry metadata;
- API keys, provider account identifiers, and key files;
- Git history, generated logs, predictions, caches, and graph workspaces;
- copied benchmark corpora and model files.

Reviewer-facing launch scripts use paths supplied through environment
variables. Optional API credentials are read at runtime and are not serialized
to `run_config.json`.

Before upload, run:

```bash
bash scripts/audit_anonymity.sh
```
