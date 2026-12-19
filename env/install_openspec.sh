#!/usr/bin/env bash
# Reproducible installer for Node.js 22 LTS + @fission-ai/openspec without consuming /workspace Ceph space.
set -euo pipefail

export NPM_CONFIG_CACHE="${NPM_CONFIG_CACHE:-/tmp/cache/npm}"
mkdir -p "$NPM_CONFIG_CACHE"

NODE_URL="https://nodejs.org/dist/latest-v22.x/"
TAR_NAME="$(curl -fsSL "$NODE_URL" | grep -oE 'node-v22\.[0-9]+\.[0-9]+-linux-x64\.tar\.gz' | head -n 1)"
if [ -z "$TAR_NAME" ]; then
    echo "Failed to resolve Node 22 tarball from $NODE_URL" >&2
    exit 1
fi

curl -fsSL "${NODE_URL}${TAR_NAME}" -o /tmp/node22.tar.gz
tar -xzf /tmp/node22.tar.gz -C /usr/local --strip-components=1
rm -f /tmp/node22.tar.gz

npm install -g @fission-ai/openspec@latest
node --version
openspec --version
