#!/bin/bash
# Installs the NBA player stats job on a Mac as a LaunchAgent that runs at 06:00 local time.
# Copies the code out of the checkout, so switching branches does not change the job. Safe to rerun.
#
#   Usage:     BUCKET=<bucket> bash deploy/mac/install.sh
#   Run now:   launchctl kickstart gui/$(id -u)/com.victor.quant-nba-stats
#   Log:       ~/Library/Logs/quant-nba-stats.log
#   Uninstall: launchctl bootout gui/$(id -u)/com.victor.quant-nba-stats
#              rm ~/Library/LaunchAgents/com.victor.quant-nba-stats.plist
#
# A Mac asleep at 06:00 runs the job when it wakes. A Mac that is off skips that day, and the next
# run catches up because each run fetches the whole season.
set -euo pipefail
: "${BUCKET:?set BUCKET}"
label=com.victor.quant-nba-stats
repo="$(cd "$(dirname "$0")/../.." && pwd)"
home="$HOME/.local/share/quant-nba-stats"
plist="$HOME/Library/LaunchAgents/$label.plist"
log="$HOME/Library/Logs/quant-nba-stats.log"
path="$(dirname "$(command -v aws)"):/usr/bin:/bin"

mkdir -p "$home" "$HOME/Library/LaunchAgents"
cp "$repo/src/stockbee/sports/nba_stats.py" "$home/nba_stats.py"
install -m 755 "$repo/deploy/mac/nba-stats-daily.sh" "$home/nba-stats-daily.sh"
uv venv -q --clear --python 3.12 "$home/venv"
uv pip install -q --python "$home/venv/bin/python" nba_api==1.12.0 pandas

cat > "$plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>Label</key><string>$label</string>
  <key>ProgramArguments</key><array><string>/bin/bash</string><string>$home/nba-stats-daily.sh</string></array>
  <key>EnvironmentVariables</key><dict>
    <key>BUCKET</key><string>$BUCKET</string>
    <key>PATH</key><string>$path</string>
  </dict>
  <key>StartCalendarInterval</key><dict><key>Hour</key><integer>6</integer><key>Minute</key><integer>0</integer></dict>
  <key>StandardOutPath</key><string>$log</string>
  <key>StandardErrorPath</key><string>$log</string>
</dict></plist>
PLIST
plutil -lint -s "$plist"
launchctl bootout "gui/$(id -u)/$label" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$plist"
echo "installed $label: 06:00 local time, log $log"
