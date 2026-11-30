#!/bin/bash
# Copy to local_key.sh (git-ignored), chmod +x. Runs the given command with the API key in ANTHROPIC_API_KEY, for that command only.
# Best: fetch the key from your password manager or keychain here instead of writing it into this file.
ANTHROPIC_API_KEY="$(security find-generic-password -s my-anthropic-key -w)" exec "$@"
