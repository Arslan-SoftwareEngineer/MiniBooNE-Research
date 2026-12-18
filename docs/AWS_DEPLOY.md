# Deploying to AWS EC2 (Module 4) and Ansible (Module 5)

## 1. Launch the instance
- AMI: Ubuntu Server 24.04 LTS. Type: **t3.small or larger** (the Angular build needs >1 GB RAM; the script also adds swap).
- Key pair: create one, keep the `.pem` safe.
- **Security group (least privilege):** inbound TCP 22 from *My IP* only; TCP 80 and 443 from 0.0.0.0/0. Nothing else
  (ports 8000/8080 are not published publicly by `compose.yaml`).
- Advanced details -> User data: paste `scripts/ec2-bootstrap.sh` and put `REPO_URL=...` at its top, or SSH in and run it with sudo.

## 2. Verify
```bash
ssh -i key.pem ubuntu@<PUBLIC_IP>
docker compose -f /opt/miniboone/compose.yaml ps        # 3 services healthy
curl -s http://<PUBLIC_IP>/api/health                    # {"status":"ok",...}
```
Open `http://<PUBLIC_IP>/` in a browser. Screenshot: EC2 console (instance + security group), `docker compose ps`, browser page.

## 3. Ansible (run on the EC2 host, where the containers live)
```bash
sudo apt-get install -y ansible
cd /opt/miniboone
ansible-galaxy collection install -r ansible/requirements.yml
ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml   # first run: changed
ansible-playbook -i ansible/inventory.ini ansible/install_monitoring.yml   # second run: changed=0 (idempotent)
```
Container names in `ansible/inventory.ini` must match `docker compose ps` (`miniboone-ml-service`, ...). Screenshot both runs.

## 4. Optional: CI deploy job
Repository -> Settings -> Secrets: `EC2_HOST`, `EC2_USER`, `EC2_SSH_KEY`; Variables: `EC2_DEPLOY=true`. The deploy job runs only on `main` after `integration-e2e` passes.

## 5. Fill the paper's placeholders
Table "Deployment measurements" in `paper/final_paper.tex` (red `\TODO{...}` entries) - replace with your measured values.
