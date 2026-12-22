# What runs in Google Cloud

- [The scheduler](#the-scheduler-ms3-editorial-point-a1) starts the GitHub workflows on time (`setup.sh`, `dispatch.yaml`).
- [The web page](#the-web-page-ms4) shows the forecasts to everybody (`page.sh`).

# The scheduler (MS3 editorial point A1)

GitHub's own schedule started the evening run of the feature pipeline 3 to 6 hours late
(16.–20.12.2026). A run started through GitHub's "Run workflow" API starts within seconds.
So a scheduler in Google Cloud starts the GitHub workflows on time, and GitHub's own
schedule stays as a fallback.

```
Cloud Scheduler (Zurich, Swiss time)
  -> Google Workflow gh-dispatch (dispatch.yaml)
       reads the GitHub token from Secret Manager
       -> GitHub API "Run workflow" (feature-pipeline.yml or retrain.yml, branch main,
          inputs source=cloud-scheduler and requested_at)
```

| Cloud Scheduler job | When (Swiss time) | Starts |
|---|---|---|
| `feature-evening` | every 30 minutes, 20:12–23:42 (8 tries; in summer 6, the Workflow skips the tries before 19:00 UTC) | `feature-pipeline.yml` |
| `feature-morning` | 06:17 | `feature-pipeline.yml` with `catch_up: true` (the last chance of the evening) |
| `retrain-monday` | Monday 07:17 | `retrain.yml` (not again if a champion was already promoted this week, `week_check.py`) |

The evening tries do not rebuild the data every 30 minutes. The job `ready` first checks
whether the evening is already on time, and if not, whether BAFU has enough readings yet
(`features/bafu_check.py`). The try from 23:40 on always rebuilds. GitHub's own schedule
(19:29 and 03:29 UTC, retrain Monday 06:37 UTC) stays in the workflows as a fallback. When
the scheduler worked, a fallback run finds the work done and stops.

## Rights (as small as Google allows)

- **GitHub token:** a fine-grained personal access token, only for the repository
  `lake-geneva-temp`, permission **Actions: Read and write** (Metadata: read is added by
  GitHub), expiry **28.02.2027** (after the end of the course, 17.01.2027). It is stored
  only in Secret Manager. It is never written into the repository, a chat or a log.
- **Secret** `github-dispatch-token`: a global secret whose data is stored only in Zurich
  (`europe-west6`). Only the service account `gh-dispatch-runner` may read it, and only
  this one secret.
- **`gh-dispatch-runner`** (the identity of the Workflow): reads the secret, writes logs
  (`roles/logging.logWriter`).
- **`gh-dispatch-scheduler`** (the identity of the Cloud Scheduler jobs): a custom role
  `ghDispatchStarter` with one permission, `workflows.executions.create`. The ready-made
  role `roles/workflows.invoker` can only be given on the whole project and can also
  cancel and read executions.
- **The Workflow** accepts only the job names `evening`, `morning` and `retrain`. The same
  token could also start `promote.yml`, but the Workflow cannot be told to.
- **Logs:** the Workflow logs the job, the HTTP status and GitHub's run number and address,
  never the token. Call logging is off and the execution history is basic. With call
  logging on, the Secret Manager connector would print the secret. The detailed history
  would record it as a variable value.

## Setting it up (once, in Cloud Shell)

1. On GitHub: Settings → Developer settings → Personal access tokens → Fine-grained
   tokens → Generate new token. Repository access: only `lake-geneva-temp`. Permissions:
   Actions: Read and write. Expiration: 28.02.2027. Copy the token (it is shown once).
2. In the Google Cloud console, open Cloud Shell in the project of the bucket and run:
   ```
   git clone https://github.com/mariamicioni/lake-geneva-temp.git
   cd lake-geneva-temp
   gcloud config set project <project id>
   bash deploy/setup.sh
   ```
   Paste the token when the script asks. Nothing is shown while you paste.
3. Running the script again is safe. It updates what exists. Pressing Enter at the token
   question keeps the stored token.

## Testing, pausing, replacing the token

- Start the whole chain once without waiting:
  `gcloud scheduler jobs run feature-evening --location=europe-west6`
  This tests every link: Cloud Scheduler, its right to start the Workflow, the message
  body, the secret and GitHub. (`gcloud workflows run` would skip Cloud Scheduler.) Do
  it after 19:00 UTC (20:00 Swiss time in winter, 21:00 in summer). Earlier, the
  Workflow skips the evening job on purpose. It starts a real run on GitHub. If this
  run publishes the evening's forecast, that evening is a commissioning evening and not
  part of the A1 statistics, which start with the first evening run by the scheduler
  alone.
- What the Workflow logged:
  `gcloud logging read 'resource.type="workflows.googleapis.com/Workflow"' --limit=10`
- Pause a job: `gcloud scheduler jobs pause feature-evening --location=europe-west6`
  (resume: `... resume ...`). GitHub's fallback keeps running.
- New token (rotation, or if a token ever leaked): create a new one on GitHub, run
  `bash deploy/setup.sh` again and paste it, then delete the old token on GitHub.

## Costs

Within the free tiers (Google's pricing pages, read on 21.12.2026):
- Cloud Scheduler: 3 jobs free per billing account. Here there are exactly 3. Jobs in
  other projects of the same billing account count too, and each extra job costs
  0.10 USD a month.
- Workflows: 5,000 internal and 2,000 external steps free per month. Here there are
  about 280 executions a month, each with one external call (GitHub) and a few internal
  steps.
- Secret Manager: one secret, read about 280 times a month.

# The web page (MS4)

`page.sh` puts the public web page (`src/lakegeneva/app/`, image `Dockerfile.app`) on
Google Cloud Run in Zurich, next to the bucket. The page has no pipeline code. It reads the
published forecasts and the monitoring report from the bucket, so it does not have to be
deployed again when there is a new forecast or a new champion.

```
Visitor -> Cloud Run service lake-geneva-page (public, no login)
             identity lake-geneva-page: may only read the bucket
             -> gs://lake-geneva-temp-data  forecasts/<S>.json, monitoring/report.json
```

## Putting it online, or a new version of it

In Cloud Shell, in the project of the bucket, after CI is green for the commit:
```
cd lake-geneva-temp
git pull
gcloud config set project <project id>
bash deploy/page.sh
```
The script asks for nothing. It builds the image of the current commit (the commit is the
name of the image), stores it in Artifact Registry, starts it and prints the address. The
address stays the same for every later version. The script changes nothing if the bucket is
not in the selected project, or if a file was changed after the commit. It says "online" only
after the new version has answered a visitor without a login.

The script uploads the image with `crane`, Google's own small program for images
([go-containerregistry](https://github.com/google/go-containerregistry), a fixed version with
its checksum), and not with `docker push`. Google's registry refuses the Docker of Cloud Shell
("connection refused"), while other programs in the same window get through. That stopped the
first two deployments on 22.12.2026, and
[others report the same](https://discuss.google.dev/t/421575).

Google gives the page two addresses, and both work. This project uses the one with the project
number (it is in the main README): it is made only of the page's name, the project number and
the region, so it stays the same even if the page is deleted and created again. The script
prints the other one, with random letters, at the end.

- What the page logged: `gcloud run services logs read lake-geneva-page --region=europe-west6 --limit=50`
- Which commit was deployed last: `gcloud run services describe lake-geneva-page --region=europe-west6 --format="value(spec.template.spec.containers[0].image)"`
- Back to an earlier version: in the console, Cloud Run → `lake-geneva-page` → Revision history → the three dots next to the version → Manage traffic → Send all traffic to one revision. The next run of `page.sh` sends all visitors to the new version again.
- Which version the visitors see: `gcloud run services describe lake-geneva-page --region=europe-west6 --format="yaml(status.traffic)"`
- Take it offline (after the course): `gcloud run services delete lake-geneva-page --region=europe-west6`

## Rights

The page is public, so its identity (service account `lake-geneva-page`) has one right:
`roles/storage.objectViewer` on this one bucket. It can read and list the files, and it
cannot change or delete them. There is no key file: Cloud Run gives the page its identity.
The bucket itself stays closed to the public.

## Costs

From Google's pricing pages, read on 22.12.2026. The machine is as small as the page allows
(1 CPU, 512 MB; 15 open tabs used 175 MB) and runs only while somebody looks at the page.

- **An open browser tab counts as "somebody looks"**, also in the background, because the
  page keeps a connection open. Zurich costs 0.0000336 USD per CPU second and 0.0000035
  USD per GB second, together about 0.13 USD per hour. The free tier covers about 35 hours a
  month. After that, a tab that stays open day and night costs about 3 USD a day. So close
  the tab after looking.
- Ten open tabs cost the same as one: the limit is one machine (`--max=1` for the whole
  service; Google may go over this limit for a short time).
- Data sent to the visitors costs about 0.12 USD per GB. A first visit loads 5.5 MB, so
  1,000 first visits cost about 0.65 USD.
- Artifact Registry: 0.5 GB of images are free, then about 0.10 USD per GB and month. One
  image is about 0.19 GB. Old images can be deleted in the console. The scan for security
  problems is off, because it costs money per image.
- The budget of the project (10 USD) sends an email. It does not stop anything.
