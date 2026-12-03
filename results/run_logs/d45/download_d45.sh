#!/bin/bash
# D45 outside-data downloads (student OK given 2026-12-03). Each dataset in its own new folder.
cd "/d/Connor's_Drive/heart-murmur/data/external/datasets"
set -x
curl -sSL -o physionet2016/training.zip https://physionet.org/files/challenge-2016/1.0.0/training.zip
curl -sSL -o physionet2016/annotations.zip https://physionet.org/files/challenge-2016/1.0.0/annotations.zip
curl -sSL -o hls_cmds/hls_cmds.zip "https://archive.ics.uci.edu/static/public/1202/hls-cmds:+heart+and+lung+sounds+dataset+recorded+from+a+clinical+manikin+using+digital+stethoscope.zip"
git clone --depth 1 https://github.com/sani002/BMD-HS-Dataset.git bmd_hs/repo
ls -la physionet2016 hls_cmds bmd_hs/repo
echo DONE
