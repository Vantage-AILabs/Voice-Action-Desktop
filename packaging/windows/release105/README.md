# Windows release 1.0.5

The release source is based on the R2 worktree and the accepted 1.0.5 Product stage. The final launcher, health check and acceptance scripts retain their staged relative paths.

The builder reuses the original R2 staging payloads, so it must be run with those payloads available; it is not a fresh build from this branch alone. Model weights, installed runtimes and installer archives are not added by this release commit. The source manifest records the release and source hashes.
