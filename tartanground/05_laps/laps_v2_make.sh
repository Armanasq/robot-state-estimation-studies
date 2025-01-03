#!/bin/bash
# usage: laps_v2_make.sh <name> <nparts>   renders parts in parallel, concatenates to deliverables/v2/cinematic_<name>.mp4
cd "$(dirname "$0")"; N=$2; D=deliverables/v2
for ((i=0;i<N;i++)); do python3 laps_v2_videos.py $1 $i $N > ../runs/logs/laps_v2_$1_$i.log 2>&1 & done; wait
: > $D/_list_$1.txt; for ((i=0;i<N;i++)); do echo "file '_part_$1_$i.mp4'" >> $D/_list_$1.txt; done
ffmpeg -y -loglevel error -f concat -safe 0 -i $D/_list_$1.txt -c copy $D/cinematic_$1.mp4 && rm -f $D/_part_$1_*.mp4 $D/_list_$1.txt
