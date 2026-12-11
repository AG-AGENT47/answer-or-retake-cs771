#!/bin/bash
# Local: copy results from the VM into results/vlm (safe to run repeatedly).
cd "$(dirname "$0")/.."; Z=$(cat gcp/.zone); VM=${VM:-aor-l4}
gcloud compute ssh $VM --zone=$Z --command='cd aor && tar czf ~/res.tgz results/vlm logs' && \
gcloud compute scp $VM:~/res.tgz /tmp/aor_res.tgz --zone=$Z && tar xzf /tmp/aor_res.tgz -C . && ls -la results/vlm logs
