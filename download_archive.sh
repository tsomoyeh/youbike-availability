#!/usr/bin/env bash
# Download the public YouBike snapshot archive (Jan-Jun 2025) into raw/
# Source: https://github.com/tses89214/youbike-historical-data (MIT license),
# which polled the official Taipei YouBike 2.0 API every 10 minutes.
set -e
cd "$(dirname "$0")"
rm -rf .archive_tmp
git clone --depth 1 --filter=blob:none --no-checkout https://github.com/tses89214/youbike-historical-data.git .archive_tmp
cd .archive_tmp
git sparse-checkout init --no-cone
printf '/data/sites/\n/data/slots/2025-*\n' > .git/info/sparse-checkout
git checkout main
cd ..
mkdir -p raw
cp -r .archive_tmp/data/sites .archive_tmp/data/slots raw/
rm -rf .archive_tmp
echo "archive ready: $(ls raw/slots | wc -l) days"
