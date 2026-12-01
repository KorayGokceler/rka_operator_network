# RKA Çözücü — 3B tam dalga PEC RCS çözücüsü

RWG tabanlı **MoM** (EFIE / MFIE / CFIE) + **MLFMA** ile radar kesit alanı (RCS) hesabı,
FastAPI backend ve web arayüzü. 1 milyon bilinmeyenli PEC küre 4 çekirdekte ~141 s / 7.2 GB.

[![Colab'da aç](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/koraygokceler/rka_operator_network/blob/claude/relaxed-dirac-jdbuzu/notebooks/rka_colab.ipynb)

- Plan, mimari ve durum: [docs/PLAN.md](docs/PLAN.md)
- Fizik konvansiyonları: [docs/CONVENTIONS.md](docs/CONVENTIONS.md)
- Modül sözleşmeleri: [docs/contracts/](docs/contracts/)
- Colab notebook: [notebooks/rka_colab.ipynb](notebooks/rka_colab.ipynb)

## Yerel kurulum (Ubuntu)
```bash
sudo apt-get install cmake g++ libeigen3-dev libhdf5-dev nlohmann-json3-dev libgtest-dev
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
pip install -e python -r backend/requirements.txt
(cd frontend && npm ci && npm run build)
backend/run.sh   # http://localhost:8000
```
