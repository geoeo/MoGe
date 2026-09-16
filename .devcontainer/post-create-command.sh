#!/usr/bin/env sh

set -eu

CONDA_NUMBER_CHANNEL_NOTICES=0
CONDA_TOS_ACCEPTED=yes
export CONDA_NUMBER_CHANNEL_NOTICES CONDA_TOS_ACCEPTED

conda config --set remote_read_timeout_secs 120

conda run -n moge3 pip install -r requirements.txt

# Make conda activation available in future bash shells and avoid duplicate lines.
conda --no-plugins init bash
if ! grep -qxF "conda activate moge3" /home/ubuntu/.bashrc; then
	echo "conda activate moge3" >> /home/ubuntu/.bashrc
fi
