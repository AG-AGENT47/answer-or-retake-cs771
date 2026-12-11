#!/bin/bash
# Local: create the L4 VM, ship code + annotations, run setup then the job queue (detached, in tmux).
set -euo pipefail
cd "$(dirname "$0")/.."
VM=${VM:-aor-l4}
ZONES=${ZONES:-"us-central1-a us-central1-b us-central1-c us-east4-a us-east4-c us-west1-a us-west4-a us-east1-b"}
for Z in $ZONES; do
  echo "trying $Z"
  if gcloud compute instances create $VM --zone=$Z --machine-type=g2-standard-8 \
      --accelerator=type=nvidia-l4,count=1 --maintenance-policy=TERMINATE \
      --image-family=common-cu129-ubuntu-2204-nvidia-580 --image-project=deeplearning-platform-release \
      --boot-disk-size=150GB --boot-disk-type=pd-balanced \
      --metadata=install-nvidia-driver=True 2>&1; then echo "$Z" > gcp/.zone; break; fi
done
Z=$(cat gcp/.zone); echo "VM in $Z"
COPYFILE_DISABLE=1 tar czf /tmp/aor_code.tgz src gcp data/raw/vqa_ann data/raw/iq_ann data/raw/Annotations.zip data/raw/iq_annotations.zip
for i in $(seq 1 30); do gcloud compute ssh $VM --zone=$Z --command="nvidia-smi -L" 2>/dev/null && break; sleep 20; done
gcloud compute scp /tmp/aor_code.tgz $VM:~/ --zone=$Z
gcloud compute ssh $VM --zone=$Z --command='mkdir -p aor && tar xzf aor_code.tgz -C aor && cd aor && mkdir -p logs && \
  tmux new -d -s job "bash gcp/vm_setup.sh > logs/setup.log 2>&1 && bash gcp/vm_queue.sh > logs/queue.log 2>&1"'
echo "launched; follow with: gcloud compute ssh $VM --zone=$Z --command='tail -f aor/logs/*.log'"
