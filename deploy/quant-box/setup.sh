#!/bin/bash
# Installs Victor's read-only quant jobs on an Ubuntu box with the AWS CLI and an instance role
# that can read/write s3://$BUCKET/research/*. Idempotent: run again after uploading new code.
#
#   quant-nba-daily.timer   06:00 New York: Kalshi KXNBAGAME backfill of the last 3 days -> S3
#   quant-gold-shadow       rootnode gold_carry shadow (simulated fills, no keys). Installed DISABLED;
#                           enable only after Eric's go (rootnode AGENTS.md).
#   quant-sync.timer        every 15 min: gold shadow state + logs -> S3
#
# Usage on the box (as root): BUCKET=<bucket> bash setup.sh
set -euo pipefail
: "${BUCKET:?set BUCKET}"
S3="s3://$BUCKET/research"
export AWS_DEFAULT_REGION="${AWS_DEFAULT_REGION:-us-east-2}"

id quant >/dev/null 2>&1 || useradd --system --home /var/lib/quant --shell /usr/sbin/nologin quant
mkdir -p /opt/quant /var/lib/quant/kalshi-daily /var/lib/quant/gold/state /var/log/quant
chown -R quant:quant /var/lib/quant /var/log/quant

for pkg in stockbee rootnode; do
  aws s3 cp --only-show-errors "$S3/code/$pkg.tar.gz" "/opt/quant/$pkg.tar.gz"
  rm -rf "/opt/quant/$pkg.new" && mkdir -p "/opt/quant/$pkg.new"
  tar -xzf "/opt/quant/$pkg.tar.gz" -C "/opt/quant/$pkg.new"
  rm -rf "/opt/quant/$pkg" && mv "/opt/quant/$pkg.new" "/opt/quant/$pkg"
done

cat > /opt/quant/nba-daily.sh <<EOF
#!/bin/bash
set -euo pipefail
day=\$(date -u +%F)
since=\$(date -u -d '3 days ago' +%F)
out=/var/lib/quant/kalshi-daily/\$day
cd /opt/quant/stockbee
PYTHONPATH=src python3 -m stockbee.prediction_markets.kalshi_collect backfill \\
  --series KXNBAGAME --since "\$since" --out "\$out"
aws s3 sync --only-show-errors "\$out" "$S3/kalshi/daily/\$day"
find /var/lib/quant/kalshi-daily -mindepth 1 -maxdepth 1 -type d -mtime +7 -exec rm -rf {} +
echo "\$(date -u +%FT%TZ) nba-daily ok \$day since \$since"
EOF

cat > /opt/quant/sync.sh <<EOF
#!/bin/bash
set -uo pipefail
aws s3 sync --only-show-errors /var/lib/quant/gold/state "$S3/gold-shadow/state"
journalctl -u quant-gold-shadow -n 300 --no-pager > /tmp/gold-shadow.log 2>&1
aws s3 cp --only-show-errors /tmp/gold-shadow.log "$S3/gold-shadow/shadow.log"
journalctl -u quant-nba-daily -n 300 --no-pager > /tmp/nba-daily.log 2>&1
aws s3 cp --only-show-errors /tmp/nba-daily.log "$S3/kalshi/nba-daily.log"
EOF
chmod +x /opt/quant/nba-daily.sh /opt/quant/sync.sh

cat > /etc/systemd/system/quant-nba-daily.service <<'UNIT'
[Unit]
Description=Kalshi KXNBAGAME daily backfill (public reads only) -> S3
After=network-online.target
Wants=network-online.target
[Service]
Type=oneshot
User=quant
ExecStart=/opt/quant/nba-daily.sh
UNIT

cat > /etc/systemd/system/quant-nba-daily.timer <<'UNIT'
[Unit]
Description=06:00 New York every day
[Timer]
OnCalendar=*-*-* 06:00 America/New_York
Persistent=true
[Install]
WantedBy=timers.target
UNIT

cat > /etc/systemd/system/quant-gold-shadow.service <<'UNIT'
[Unit]
Description=rootnode gold_carry shadow (simulated fills, no keys)
After=network-online.target
Wants=network-online.target
[Service]
User=quant
WorkingDirectory=/opt/quant/rootnode
ExecStart=/usr/bin/python3 -u -m rootnode.gold_carry shadow --capital 100000 --interval 60 --state-dir /var/lib/quant/gold/state
Restart=always
RestartSec=30
[Install]
WantedBy=multi-user.target
UNIT

cat > /etc/systemd/system/quant-sync.service <<'UNIT'
[Unit]
Description=Sync quant state and logs to S3
[Service]
Type=oneshot
ExecStart=/opt/quant/sync.sh
UNIT

cat > /etc/systemd/system/quant-sync.timer <<'UNIT'
[Unit]
Description=Every 15 minutes
[Timer]
OnBootSec=5min
OnUnitActiveSec=15min
[Install]
WantedBy=timers.target
UNIT

systemctl daemon-reload
systemctl enable --now quant-nba-daily.timer quant-sync.timer
systemctl is-active --quiet quant-gold-shadow && systemctl restart quant-gold-shadow
echo "setup ok: nba timer + sync timer on; gold shadow $(systemctl is-enabled quant-gold-shadow 2>/dev/null || echo disabled)"
