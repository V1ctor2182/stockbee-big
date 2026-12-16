#!/bin/bash
# Fetches the current NBA season's player stats and uploads them to S3. Started by launchd at 06:00.
# Runs on a Mac because stats.nba.com times out from the EC2 box.
# Every run ends with one line: "nba-stats OK ..." or "nba-stats FAILED <reason> ...".
set -uo pipefail
: "${BUCKET:?set BUCKET}"
home="$(cd "$(dirname "$0")" && pwd)"
dest="s3://$BUCKET/research/nba_stats"
out="$home/out"

now() { date '+%F %T %Z'; }
fail() { echo "$(now) nba-stats FAILED $1"; exit 1; }

echo "$(now) nba-stats start"

# After a wake from sleep the network can take a moment.
for _ in $(seq 1 30); do
  curl -s -o /dev/null -m 5 https://sts.us-east-2.amazonaws.com && break
  sleep 10
done

if ! err="$(aws sts get-caller-identity 2>&1 >/dev/null)"; then
  echo "$err"
  case "$err" in
    *onnect*|*timed\ out*) fail "AWS_UNREACHABLE: no network or AWS is down" ;;
    *) fail "AWS_LOGIN_EXPIRED: run 'aws login' in a terminal, then: launchctl kickstart gui/$(id -u)/com.victor.quant-nba-stats" ;;
  esac
fi

rm -rf "$out"
"$home/venv/bin/python" "$home/nba_stats.py" --current-only --out "$out" || fail "FETCH: stats.nba.com"
[ -d "$out" ] || { echo "$(now) nba-stats OK no games yet this season, nothing uploaded"; exit 0; }
aws s3 cp --recursive --only-show-errors "$out" "$dest" || fail "UPLOAD: $dest"
echo "$(now) nba-stats OK $(find "$out" -name '*.csv.gz' | wc -l | tr -d ' ') files -> $dest"
