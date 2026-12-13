#!/bin/bash
# Install gpupoold as a launchd agent on this Mac (meant for the always-on Mac mini).
#
#   ./scripts/install-macos.sh            install or update, then (re)start
#   ./scripts/install-macos.sh uninstall  stop and remove the agent
#
# Leaves your config and ledger alone on reinstall.
set -euo pipefail

LABEL="com.computebound.gpupoold"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$HOME/.gpupool-venv"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
LOG="$HOME/Library/Logs/gpupoold.log"
CONFIG="$HOME/.config/gpupool/config.toml"
DOMAIN="gui/$(id -u)"

if [ "${1:-}" = "uninstall" ]; then
    launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
    rm -f "$PLIST"
    echo "removed $LABEL (venv, config and ledger kept)"
    exit 0
fi

# 1. venv with gpupool and every backend CLI
if command -v uv >/dev/null; then
    [ -d "$VENV" ] || uv venv --python 3.12 "$VENV"
    uv pip install --python "$VENV/bin/python" -e "$REPO[all]"
else
    [ -d "$VENV" ] || python3 -m venv "$VENV"
    "$VENV/bin/pip" install -q --upgrade pip
    "$VENV/bin/pip" install -q -e "$REPO[all]"
fi

# 2. config, with a random API token the first time
if [ ! -f "$CONFIG" ]; then
    "$VENV/bin/gpupool" init
    TOKEN="$(openssl rand -hex 24)"
    sed -i '' "s/^token = \"\"  *# server token.*/token = \"$TOKEN\"  # server token/" "$CONFIG"
    # the mini's own CLI goes through the daemon too, so there is one queue
    sed -i '' "s|^server = \"\"|server = \"http://127.0.0.1:8765\"|" "$CONFIG"
    sed -i '' "s/^token = \"\"$/token = \"$TOKEN\"/" "$CONFIG"
    echo "API token written to $CONFIG"
fi

# 3. launchd agent. PATH must include the venv (kaggle, colab, modal) and Homebrew.
mkdir -p "$(dirname "$PLIST")" "$(dirname "$LOG")"
cat > "$PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key><string>$LABEL</string>
  <key>ProgramArguments</key>
  <array>
    <string>$VENV/bin/gpupool</string>
    <string>serve</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key><string>$VENV/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin</string>
  </dict>
  <key>RunAtLoad</key><true/>
  <key>KeepAlive</key><true/>
  <key>StandardOutPath</key><string>$LOG</string>
  <key>StandardErrorPath</key><string>$LOG</string>
</dict>
</plist>
EOF

launchctl bootout "$DOMAIN/$LABEL" 2>/dev/null || true
launchctl bootstrap "$DOMAIN" "$PLIST"
sleep 2
if curl -s -o /dev/null "http://127.0.0.1:8765/"; then
    echo "gpupoold is up: http://127.0.0.1:8765/  (log: $LOG)"
else
    echo "gpupoold did not answer yet; check $LOG"
fi

cat <<EOF

Next, on this Mac:
  $VENV/bin/gpupool doctor              # ssh to spark, kaggle/colab/modal logins
  tailscale serve --bg 8765             # https://<this-mac>.<tailnet>.ts.net
  sudo pmset -a sleep 0                 # never sleep (display sleep is fine)

On each client machine:
  export GPUPOOL_SERVER=https://<this-mac>.<tailnet>.ts.net
  export GPUPOOL_TOKEN=<token from $CONFIG>
  claude mcp add gpupool -e GPUPOOL_SERVER=\$GPUPOOL_SERVER -e GPUPOOL_TOKEN=\$GPUPOOL_TOKEN -- gpupool mcp
EOF
