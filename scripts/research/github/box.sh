#!/bin/bash
# box.sh ENV_DIR: enter the sandbox once (own mount, pid, network and ipc namespaces), then run pool.py inside.
set -e
R=$(mktemp -d /tmp/box.XXXX); mount -t tmpfs -o size=1500m tmpfs $R
for d in usr lib lib64 bin; do mkdir -p $R/$d; mount --rbind /$d $R/$d; mount -o remount,ro,bind $R/$d; done
mkdir -p $R/home/claude/oldenv $R/repos $R/data $R/work $R/out $R/tmp $R/proc $R/dev $R/etc
P=$(dirname $(dirname $(readlink -f /home/claude/oldenv/bin/python)))
mount --bind /home/claude/oldenv $R/home/claude/oldenv; mount -o remount,ro,bind $R/home/claude/oldenv
case $P in /usr*) ;; *) mkdir -p $R$P; mount --bind $P $R$P; mount -o remount,ro,bind $R$P;; esac
mount --bind /home/claude/gh $R/repos; mount -o remount,ro,bind $R/repos
mount --bind ${DATA:-/home/claude/sweep/data} $R/data; mount -o remount,ro,bind $R/data
cp /home/claude/sweep/{worker,pool}.py $R/work/; cp ${JOBS:-/home/claude/sweep/jobs.json} $R/work/jobs.json; mount --bind /home/claude/sweep/${OUT:-run2} $R/out
for n in null zero urandom random; do touch $R/dev/$n; mount --bind /dev/$n $R/dev/$n; done
mkdir -p $R/dev/shm; chmod 1777 $R/tmp $R/dev/shm; echo 'nobody:x:65534:65534::/tmp:/bin/false' > $R/etc/passwd
mount -t proc proc $R/proc
cd /; exec chroot $R /usr/bin/setpriv --reuid=65534 --regid=65534 --clear-groups --no-new-privs --bounding-set=-all --inh-caps=-all \
 /usr/bin/env -i PATH=/usr/bin:/bin HOME=/tmp NUMBA_CACHE_DIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "$@"
