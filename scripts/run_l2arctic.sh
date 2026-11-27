#!/bin/bash
# Waits for the browser download of L2-ARCTIC v5.0, unpacks, extracts GOP, scores (PROTOCOL_l2arctic_frozen.md).
cd "$(dirname "$0")/.."; PY=.venv/bin/python
echo "waiting for download $(date)"
while :; do
  Z=$(ls -t ~/Downloads/*[Ll]2*[Aa][Rr][Cc][Tt][Ii][Cc]*.zip 2>/dev/null | head -1)
  if [ -n "$Z" ] && ! ls ~/Downloads/*.download ~/Downloads/*.crdownload >/dev/null 2>&1; then
    s1=$(stat -f %z "$Z"); sleep 60; s2=$(stat -f %z "$Z"); [ "$s1" = "$s2" ] && unzip -tq "$Z" >/dev/null 2>&1 && break
  fi
  sleep 60
done
echo "got $Z $(date)"
mkdir -p ~/l2arctic/raw ~/l2arctic/data
unzip -q -o "$Z" -d ~/l2arctic/raw
find ~/l2arctic/raw -name "*.zip" | while read z; do unzip -q -o "$z" -d ~/l2arctic/data; done
# if speakers were not zipped individually, link speaker dirs
find ~/l2arctic/raw -maxdepth 3 -type d -name annotation | while read a; do d=$(dirname "$a"); ln -sfn "$d" ~/l2arctic/data/$(basename "$d"); done
ls ~/l2arctic/data | head -30
$PY scripts/l2arctic_check.py items || exit 1
$PY src/pron/extract.py --list data/pron/l2a_items.csv --out ~/sandi-pron/l2a_gop --log-every 300 || exit 1
$PY scripts/l2arctic_check.py score
echo L2A_DONE $(date)
