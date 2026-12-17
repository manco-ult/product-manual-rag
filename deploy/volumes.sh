#!/usr/bin/env bash
# Offline backup and restore for this Compose project only. Use trusted archives.
set -euo pipefail
umask 077

if [[ $# != 2 || ( $1 != backup && $1 != restore ) ]]; then
  echo 'Usage: bash deploy/volumes.sh backup|restore /path/to/snapshot.tar.gz' >&2
  exit 2
fi
archive="$2"
[[ "$archive" = /* ]] || archive="$PWD/$archive"
cd "$(dirname "$0")"
compose=("${DOCKER_CLI:-docker}" compose --env-file .env -f compose.yaml)
if [[ -n "${COMPOSE_PROJECT_NAME:-}" ]]; then
  compose+=(-p "$COMPOSE_PROJECT_NAME")
fi
running=$("${compose[@]}" ps --status running -q)
if [[ -n "$running" ]]; then
  echo 'Stop the project before copying its volumes.' >&2
  exit 1
fi
run=("${compose[@]}" run --rm --no-deps -T archive)
if [[ "$1" == backup ]]; then
  if [[ -e "$archive" ]]; then
    echo 'Choose a new archive path.' >&2
    exit 1
  fi
  tmp=$(mktemp "$archive.partial.XXXXXX")
  trap 'rm -f -- "$tmp"' EXIT
  "${run[@]}" sh -ec '
    test -s etcd/member/snap/db && test -s mongo/WiredTiger && test -d manual-files/.minio.sys &&
    test -d milvus-minio/.minio.sys || { echo "Missing storage data" >&2; exit 1; }
    tar --sparse -czf - etcd milvus-minio milvus manual-files mongo mongo-config
  ' > "$tmp"
  tar -tzf "$tmp" > /dev/null
  ln -- "$tmp" "$archive"
  echo "Backup saved to $archive"
else
  tar -tzf "$archive" > /dev/null
  "${run[@]}" sh -ec '
    for dir in etcd milvus-minio milvus manual-files mongo mongo-config; do
      test -z "$(ls -A "$dir")" || { echo "Refusing to overwrite $dir" >&2; exit 1; }
    done
    tar --numeric-owner -xzf -
  ' < "$archive"
  echo 'Restored. Start the project with its original credentials.'
fi
