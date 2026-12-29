# Deploy to one AWS Lightsail instance (pre-production test)

One server runs everything with `docker-compose.prod.yml`: Caddy (HTTPS), the backend, Qdrant
and Redis. Visitors reach ports 80 and 443 only.

**These cost money until you delete them:** the instance (the 8 GB / 2 vCPU plan, billed while it
exists, running or stopped), any snapshots, and a static IP that is **not** attached to an instance.
Check current prices on the Lightsail pricing page. Groq and Cohere usage is billed by them.

**The chat and voice endpoints are public.** Each visitor IP is rate limited (see below), but many
addresses together can still spend your Groq and Cohere quota. Share the URL only with testers, set
spending limits in both consoles, and take the server down after the test.

## Limits and a busy assistant

- **Per visitor IP**, set by `RATE_LIMIT_*` in `.env` (defaults in `.env.production.example`): 20 chat,
  6 voice and 5 feedback requests a minute, 300 chat and 40 voice a day; 0 turns one off. Over a
  limit the API answers 429. Counts are in memory, so a restart clears them. Testers behind one
  office address share these counts.
- **Groq's own limits** apply to all visitors together. A Groq 429 is retried for up to about 8 s,
  then sent once to `LLM_FALLBACK_MODEL` if you set one. After that, or on a Groq 5xx, the visitor
  is told the assistant is busy (503). The cause is in
  `docker compose -f docker-compose.prod.yml logs backend`.

After changing `.env`, run `docker compose -f docker-compose.prod.yml up -d`.

## 1. Create the instance

In the [Lightsail console](https://lightsail.aws.amazon.com/):

1. **Create instance** → region **Stockholm (eu-north-1)** → **Linux/Unix** → **OS only** →
   **Ubuntu 24.04 LTS**.
2. Plan: **8 GB RAM, 2 vCPU**. No GPU is needed.
3. Name it (for example `nti-chatbot-test`) and create it.

## 2. Static IP and firewall

1. **Networking → Create static IP**, attach it to the instance.
2. Instance → **Networking → IPv4 firewall**: keep SSH (22), HTTP (80), add **HTTPS (443)**, and
   add **Custom UDP 443** (HTTP/3, optional). Restrict SSH to your own IP address. Add nothing else.
3. Do the same in the IPv6 firewall, or disable IPv6.

Your host name, without a domain: the IP with dashes plus `.sslip.io`, so `13.48.1.2` becomes
`13-48-1-2.sslip.io`. With a real domain, point an `A` record at the static IP and use that name.

## 3. SSH

Download the region's key from **Account → SSH keys**, then from your machine:

```bash
ssh -i /path/to/LightsailDefaultKey-eu-north-1.pem ubuntu@<static-ip>
```

## 4. Install Docker

On the server:

```bash
sudo apt-get update && sudo apt-get install -y ca-certificates curl git
sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu $(. /etc/os-release && echo $VERSION_CODENAME) stable" | sudo tee /etc/apt/sources.list.d/docker.list
sudo apt-get update && sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-buildx-plugin docker-compose-plugin
sudo usermod -aG docker ubuntu
```

Add 4 GB of swap as a safety margin for builds and model loading:

```bash
sudo fallocate -l 4G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

Log out and back in (for the `docker` group), then check: `docker compose version`.

## 5. Clone and configure

```bash
git clone https://github.com/Mosapmohamd/NTI-ChatBot.git
cd NTI-ChatBot
# Before the deploy branch is merged: git switch chore/lightsail-deploy
cp .env.production.example .env && chmod 600 .env
openssl rand -hex 32    # use the output as FEEDBACK_HASH_SECRET
nano .env               # PUBLIC_HOST, GROQ_API_KEY, COHERE_API_KEY, FEEDBACK_HASH_SECRET
```

Type the keys into this file only. `docker compose config` prints them, so do not paste its output
anywhere.

## 6. Start

```bash
docker compose -f docker-compose.prod.yml up -d --build
docker compose -f docker-compose.prod.yml ps
```

The first build downloads several GB. Caddy gets the certificate on its first start, which needs
ports 80 and 443 open and `PUBLIC_HOST` resolving to this server.

## 7. Load the data

The server's Qdrant starts empty. Use one of the two.

**A copies whatever your local index holds, old or new. B indexes the chunks committed in the
repo.** Before using A, compare the two on your machine (from `backend/`):

```bash
python -m app.retrieval.build_index info      # "points" in your local index
python -c "import json; print(sum(json.loads(l).get('indexable', True) for l in open('../data/chunked/chunks.jsonl', encoding='utf-8') if l.strip()))"
```

If the numbers differ, your index was built from other data: run
`python -m app.retrieval.build_index rebuild` locally first (it keeps the previous version for
`rollback`), or use B.

### A. Copy your local index (snapshot)

On your machine, with your local Qdrant running (`docker compose up -d qdrant`):

```bash
python scripts/qdrant_snapshot.py export
# prints snapshots/nti_chunks_v<timestamp>.snapshot
scp -i /path/to/key.pem snapshots/nti_chunks_v*.snapshot ubuntu@<static-ip>:NTI-ChatBot/
```

On the server (use the exact file name; it must keep it, as it names the collection):

```bash
python3 scripts/qdrant_snapshot.py restore nti_chunks_v<timestamp>.snapshot
docker compose -f docker-compose.prod.yml restart backend
```

It prints the number of points behind the `nti_chunks` alias.

### B. Fallback: index again on the server

This embeds `data/chunked/chunks.jsonl` (from the repo) with BGE-M3 on the CPU. It downloads the
model (about 2.3 GB) and takes a while on 2 vCPUs.

```bash
docker compose -f docker-compose.prod.yml exec backend python -m app.retrieval.build_index rebuild --backend bge-m3
docker compose -f docker-compose.prod.yml exec backend python -m app.retrieval.build_index info
docker compose -f docker-compose.prod.yml restart backend
```

The index and the app must use the same model: `BAAI/bge-m3`, `EMBEDDING_DIM=1024`, collection
`nti_chunks`. The compose file sets the last two.

## 8. Smoke tests

Set `H=https://<host>`.

```bash
curl -s $H/health
curl -s $H/transcribe/status
```

Expect `"model":"cohere-transcribe-2.0"` and `"device":"api"`.

The first question downloads (option A) and loads the embedding model, which takes minutes. After any
later restart it loads the model again, which can exceed the widget's 60 s timeout. So after every
start or update, ask one question from the command line first:

```bash
curl -s -m 900 $H/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"smoke-1","message":"What is the HireReady program at NTI?","lang":"en"}'
curl -s -m 120 $H/chat -H 'Content-Type: application/json' \
  -d '{"session_id":"smoke-2","message":"What is the price of a flight to Paris?","lang":"en"}'
```

The first answer has sources; the second is a refusal with the Contact Us link.

```bash
curl -s -o /dev/null -w '%{http_code}\n' $H/feedback -H 'Content-Type: application/json' \
  -d '{"session_id":"smoke-1","outcome":"rated","stars":5,"trigger":"thanks"}'
docker compose -f docker-compose.prod.yml exec backend python -c \
  "import sqlite3; print(sqlite3.connect('/srv/.sessions/nti_feedback.sqlite').execute('select count(*) from feedback').fetchone()[0])"
```

Expect a 2xx status and a count of at least 1. Then check health and memory:

```bash
docker compose -f docker-compose.prod.yml ps    # every service "healthy"
free -h                                         # look at "available"
docker stats --no-stream
```

Open `$H/` in a browser and ask one question by text and one by voice (the microphone needs HTTPS).
From your own machine, `curl -m 5 http://<static-ip>:6333` must fail.

## Update

```bash
cd NTI-ChatBot && git pull
docker compose -f docker-compose.prod.yml up -d --build
docker image prune -f
```

Then send one warm-up `/chat` request (section 8). If `data/chunked/chunks.jsonl` changed, also run
the rebuild in 7B.

Volumes are kept. **Never** run `down -v`: it deletes the index, the feedback and the certificates.
After a change to `.env`, run `up -d` again. After a change to the `Caddyfile`, run
`docker compose -f docker-compose.prod.yml restart caddy`.

## Back up the feedback

On the server (SQLite's backup call is safe while the app is writing):

```bash
docker compose -f docker-compose.prod.yml exec backend python -c \
  "import sqlite3; s=sqlite3.connect('/srv/.sessions/nti_feedback.sqlite'); d=sqlite3.connect('/tmp/fb.sqlite'); s.backup(d); d.close()"
docker compose -f docker-compose.prod.yml cp backend:/tmp/fb.sqlite ./nti_feedback_backup.sqlite
```

On your machine:

```bash
scp -i /path/to/key.pem ubuntu@<static-ip>:NTI-ChatBot/nti_feedback_backup.sqlite .
```

Keep the file private: it holds visitors' comments. Run this after at least one chat has been
rated; the database file does not exist before that.

## Problems

- **No certificate:** `docker compose -f docker-compose.prod.yml logs caddy`. Check the firewall and
  `PUBLIC_HOST`. `sslip.io` is shared, so Let's Encrypt can rate limit it; Caddy then tries another
  authority by itself. Do not delete the `caddy_data` volume to retry.
- **A service is unhealthy:** `docker compose -f docker-compose.prod.yml logs <service>`.
- **Answers are always refusals:** check the index with
  `docker compose -f docker-compose.prod.yml exec backend python -m app.retrieval.build_index info`.

## Teardown (stops the Lightsail charges)

- [ ] Back up the feedback (above) and confirm the file is on your machine.
- [ ] Lightsail → instance → **Delete**.
- [ ] Networking → static IP → **Delete** (a detached static IP is billed).
- [ ] **Snapshots** tab → delete manual snapshots, and check for automatic snapshots.
- [ ] Revoke the Groq and Cohere keys used on the server.
- [ ] Next day: check the AWS Billing console for anything left.
