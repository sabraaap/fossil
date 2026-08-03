#!/usr/bin/env bash

set -euo pipefail

FOSSIL_SITE_PACKAGES="$(uv run python -c 'import site; print(site.getsitepackages()[0])')"

patch -u "${FOSSIL_SITE_PACKAGES}/torch_ac/algos/a2c.py" \
  < patches/torch_ac@1.4.0.algos.a2c.py.patch
patch -u "${FOSSIL_SITE_PACKAGES}/torch_ac/algos/base.py" \
  < patches/torch_ac@1.4.0.algos.base.py.patch
patch -u "${FOSSIL_SITE_PACKAGES}/torch_ac/algos/ppo.py" \
  < patches/torch_ac@1.4.0.algos.ppo.py.patch
