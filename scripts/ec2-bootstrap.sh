#!/usr/bin/env bash
# Bootstrap an Ubuntu 22.04/24.04 EC2 instance: Docker + Compose plugin, swap, clone, start the stack.
# Use as EC2 "user data" or run once with sudo:  sudo REPO_URL=https://github.com/<you>/<repo>.git bash ec2-bootstrap.sh
set -euo pipefail
REPO_URL="${REPO_URL:?set REPO_URL to your https clone URL of the repository}"
APP_DIR="${APP_DIR:-/opt/miniboone}"

apt-get update -y
apt-get install -y --no-install-recommends ca-certificates curl git
if ! command -v docker >/dev/null; then
  install -m 0755 -d /etc/apt/keyrings
  curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
  . /etc/os-release
  echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${VERSION_CODENAME} stable" \
    > /etc/apt/sources.list.d/docker.list
  apt-get update -y
  apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
fi
systemctl enable --now docker
usermod -aG docker ubuntu 2>/dev/null || true

# the Angular build needs memory; add 2 GB swap on small instances
if ! swapon --show | grep -q .; then
  fallocate -l 2G /swapfile && chmod 600 /swapfile && mkswap /swapfile && swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

if [ -d "$APP_DIR/.git" ]; then git -C "$APP_DIR" pull --ff-only; else git clone "$REPO_URL" "$APP_DIR"; fi
cd "$APP_DIR"
[ -f .env ] || cp .env.example .env
docker compose up -d --build
docker compose ps
