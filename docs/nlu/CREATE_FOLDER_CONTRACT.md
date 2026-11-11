# CREATE_FOLDER role contract (NLU schema v0.1)

- Required NLU slot: `NEW_NAME`.
- Optional NLU slot: `DESTINATION`.
- A supplied `DESTINATION` **must** be resolved; a missing or ambiguous supplied destination is never silently discarded.
- When no destination was spoken, a valid resolver draft may use `resolution_status="complete"` and `arguments.destination_id=null`. **"complete" means the parser/entity-resolution draft is internally consistent; it is not execution authorization.**
- The downstream policy/executor must **never** assume a location from the model. A missing destination can only use an explicitly configured, allowlisted workspace default that is shown to the user and confirmed; otherwise ask for the destination. All mutation paths require verifier, fresh registry checks, preview and explicit confirmation.
- The existing notebook is an archived research snapshot. Its embedded source may reproduce the older runtime when rerun. The canonical corrected runtime is `src/resolver/er_runtime.py`, with regression checks in `tests/resolver/test_er_runtime_contract.py`.
- The example registry contains `demo://` paths only. No real filesystem operations are performed by the resolver.
