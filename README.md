# pdc-a2-fa23-bcs-067 — Food-101 multi-GPU training + Jenkins retraining pipeline

**Student:** Muhammad Huzam Assar — **FA23-BCS-067** — CSC334 PDC, Assignment 2 (Fall 2026)

| Item | Value |
|---|---|
| Split seed | 366760647 (`config/FA23-BCS-067.json`) |
| Model | ResNet-50 (ImageNet V2 weights), fine-tuned, AMP fp16, DistributedDataParallel (one process per GPU) on 2×T4 |
| Kaggle kernel | `huzamm/pdc-a2-fa23-bcs-067-train` (script, GPU T4 x2, internet on) |
| Kaggle datasets (private) | `huzamm/fa23-bcs-067-batches`, `huzamm/fa23-bcs-067-checkpoint` |
| Docker Hub | `huzam/fa23-bcs-067-food101` (`:latest`, `:build-N`) |
| App | `http://13.48.225.105:8000/accuracy`, `POST http://13.48.225.105:8000/predict` (field `image`) |
| Jenkins | `http://13.48.225.105:8080/job/pdc-a2-fa23-bcs-067/` — webhook `http://13.48.225.105:8080/github-webhook/` |

## Layout
```
config/FA23-BCS-067.json   personal config (seed)
split.py                   instructor's split script (unchanged)
data/                      grader pushes batch_01.csv here
kaggle/train.py            training script (first run + retrain)
kaggle/kernel-metadata.json
app/main.py                FastAPI: GET /accuracy, POST /predict
Dockerfile
jenkins/build.sh           Execute-shell build step of the Freestyle job
ec2/user-data.sh           EC2 bootstrap: Docker, Jenkins (+job, security), Kaggle CLI
ec2/first_run.sh           Part-I: first training + first deploy
ec2/first-run-job.xml      Jenkins job `pdc-a2-first-run` that runs first_run.sh with the stored credentials
ec2/make_test_batch.py     make a small batch from train.txt to test the loop
```

## How it works
1. **Part-I** – `ec2/first_run.sh` pushes `kaggle/train.py` to Kaggle (T4 x2). No `model.pt` in the checkpoint dataset ⇒ first run: 16 epochs on all 70,700 train images. Epoch 1 runs on **1 GPU**, epochs 2–16 on **2 GPUs** (DataParallel), so `metrics.json → epoch_times` gives the speedup. Test top-1 on the 20,200 test images is written to `metrics.json`; the model is saved as fp16 `model.pt`. The image is built with both files inside and started with `docker run -d --restart always -p 8000:8000`.
2. **Part-II** – a push to GitHub fires the webhook → Jenkins Freestyle job runs `jenkins/build.sh`:
   1. `git diff --name-only HEAD~1 HEAD -- data/` → new batch csv (none ⇒ stop). Uploaded with `kaggle datasets version`; waits until `kaggle datasets status` = ready.
   2. `kaggle kernels push -p … --accelerator NvidiaTeslaT4` (log prints the GPU count).
   3. Polls `kaggle kernels status` (40-min timeout, fails on error).
   4. `kaggle kernels output` → `model.pt`, `metrics.json` (`model_version = build-$BUILD_NUMBER`).
   5. **Gate**: new accuracy vs `curl $APP_URL/accuracy` (0 if down). Better ⇒ new checkpoint version, `docker build`, push `:latest` + `:build-N`, `docker rm -f` + `docker run`, print **model deployed**. Otherwise print **model rejected** and exit 0.
   Retrain = load checkpoint, 5 epochs on batch rows + 30,000 random train.txt images, low LR.

## Setup steps (in order)
1. **GitHub**: create the **public** repo `pdc-a2-fa23-bcs-067`, push this folder (branch `main`), add collaborator `qasimalik@gmail.com`.
2. **Kaggle**: phone-verify the account; Settings → API → *Create New Token* (kaggle.json has username + key).
3. **Docker Hub**: create public repo `fa23-bcs-067-food101`; Account settings → Personal access tokens → Read/Write/Delete token.
4. **AWS EC2**: Ubuntu 24.04, **m7i-flex.large** (8 GB, free-tier eligible), 30 GB gp3, security group inbound 22, 8000, 8080 (0.0.0.0/0). Paste `ec2/user-data.sh` (with your GitHub user) as *User data*. Wait about 10 minutes.
5. **Part-I**: in Jenkins run the job **pdc-a2-first-run** (Build Now) after step 6. Or, by hand in an EC2 Instance Connect terminal:
   ```bash
   cd ~/pdc-a2-fa23-bcs-067
   export KAGGLE_USERNAME=<kaggle-user> KAGGLE_KEY=<kaggle-key> DOCKER_USER=<dockerhub-user> DOCKER_TOKEN=<dockerhub-token>
   nohup bash ec2/first_run.sh > first_run.log 2>&1 &   # ~70 min
   ```
   Then copy `artifacts/train.txt` / `test.txt` if needed.
6. **Jenkins** `http://<IP>:8080` → login `admin` / password from `sudo cat /var/lib/jenkins/admin-password.txt` → Manage Jenkins → Credentials → (global) add two *Username with password*: ID `kaggle-api` (Kaggle user / key) and ID `dockerhub` (Docker Hub user / token). Security is already "Logged-in users can do anything" + "Allow anonymous read access".
7. **GitHub webhook**: repo → Settings → Webhooks → Payload URL `http://<IP>:8080/github-webhook/`, content type `application/json`, *Just the push event*.
8. **Test the loop**: `python ec2/make_test_batch.py artifacts/train.txt data/batch_test.csv 1000`, commit, push → build must end in "model deployed" or "model rejected".
