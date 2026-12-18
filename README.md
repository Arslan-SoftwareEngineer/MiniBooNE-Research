# MiniBooNE-Robust: targeted robustness of tabular classifiers, with a reproducible DevOps pipeline

Semester VII DevOps & Reproducible Research Capstone - Muhammad Arslan Jaffer (Reg. 231991), Air University.

## 1. Research and dataset
- **Data:** MiniBooNE particle identification (UCI / OpenML 41150): 130,064 events x 50 features; 129,596 after removing `-999` rows. File: `dataset/MiniBooNE_PID.csv`; see `dataset/DATA_DICTIONARY.md`.
- **Base paper (replicated):** Fakoor et al., *Fast, Accurate, and Simple Models for Tabular Data via Augmented Distillation*, NeurIPS 2020 (MiniBooNE accuracy ~94.4-94.9%, verify against its Table S3).
- **Gap and novelty:** nobody tests behaviour under missing/noisy sensors. We study sensor dropout (10-40%), targeted Gaussian noise on the 5 most/least important features, and a dropout-augmented XGBoost (`ml-service/robustness.py`).
- **Results:** `docs/results.json`; manuscripts in `paper/` (`Base_Paper.pdf`, `Journal_Manuscript.pdf`, IEEEtran LaTeX sources). Regenerate everything: `python ml-service/train.py && python paper/make_assets.py`.
- **Model file:** `ml-service/models/model_bundle.joblib` (joblib, not pkl).

## 2. Architecture
```mermaid
flowchart LR
  B[Browser] --> N[Angular + nginx :80]
  N -- /api --> P[PHP 8.3 API + SQLite]
  P -- REST --> M[Flask + XGBoost]
```
Folders: `backend-php/`, `ml-service/`, `frontend/`, `dataset/`, `ansible/`, `paper/`, `.github/workflows/`, `compose.yaml`.

## 3. Local and Docker guide
```bash
cp .env.example .env
docker compose up -d --build          # http://localhost
./scripts/e2e.sh http://localhost     # 20 end-to-end checks
```
Without Docker: `pip install -r ml-service/requirements.txt && python ml-service/app.py` (port 8000); `cd backend-php && composer install && php -S 127.0.0.1:8080 -t public`; `cd frontend && npm ci && npm start`.
Tests: `pytest ml-service/tests`, `cd backend-php && composer lint stan test`, `cd frontend && npm run lint && npm test`.
Image tags: `./scripts/tag-images.sh` (v1.0.0 and latest).

## 4. CI/CD evidence
Workflows: `backend-ci.yml`, `frontend-ci.yml`, `ml-ci.yml` (independent) and `integration-e2e.yml` (compose + e2e, gates the deploy job).
Screenshots to add in `docs/evidence/`: green run of each workflow; a deliberately broken backend commit failing only `backend-ci`.

## 5. AWS EC2 and Ansible proof
See `docs/AWS_DEPLOY.md`. Add screenshots: EC2 instance and security group, public-IP page, `ansible-playbook` first run (changed) and second run (changed=0).

## 6. Manuscript
`paper/Journal_Manuscript.pdf` (source `paper/final_paper.tex`, IEEEtran; Overleaf: upload the `paper/` folder). Base paper: `paper/Base_Paper.pdf`.

## Citation
Fakoor, Mueller, Erickson, Chaudhari, Smola. NeurIPS 2020. Roe, B. (2005) MiniBooNE particle identification, UCI, doi:10.24432/C5QC87.
