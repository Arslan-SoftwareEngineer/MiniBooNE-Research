#!/usr/bin/env bash
# Semantic image tags: compose builds <ns>/<service>:vX.Y.Z; this adds :latest (and :vX.Y, :vX).
#   APP_VERSION=v1.0.0 docker compose build && scripts/tag-images.sh
set -euo pipefail
NS="${IMAGE_NAMESPACE:-miniboone}"
VER="${APP_VERSION:-v1.0.0}"
MINOR="${VER%.*}"; MAJOR="${MINOR%.*}"
for svc in ml-service backend-php frontend; do
  for tag in latest "$MINOR" "$MAJOR"; do
    docker tag "$NS/$svc:$VER" "$NS/$svc:$tag"
  done
done
docker images "$NS/*" --format 'table {{.Repository}}\t{{.Tag}}\t{{.ID}}\t{{.Size}}'
