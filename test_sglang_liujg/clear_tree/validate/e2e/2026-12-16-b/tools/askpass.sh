#!/bin/sh
# Prints the SSH password from the environment. The password is not stored here.
if [ -z "${CT_SSH_PASS:-}" ]; then
  exit 1
fi
printf '%s\n' "$CT_SSH_PASS"
