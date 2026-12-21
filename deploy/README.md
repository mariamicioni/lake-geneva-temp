# The scheduler in Google Cloud (MS3 editorial point A1)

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
| `retrain-monday` | Monday 07:17 | `retrain.yml` (at most one automatic retrain per week, `week_check.py`) |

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
