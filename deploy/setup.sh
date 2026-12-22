#!/usr/bin/env bash
# Based on the Google Cloud documentation: "Schedule a workflow using Cloud Scheduler",
# "Create and manage custom roles", Secret Manager "Create a secret" / "Add a secret
# version" and the gcloud reference of workflows deploy and scheduler jobs (read on
# 21.12.2026).
#
# Sets up the scheduler in Google Cloud (MS3 editorial point A1): the Google Workflow
# gh-dispatch (deploy/dispatch.yaml), the GitHub token in Secret Manager, two service
# accounts with as few rights as possible, and three Cloud Scheduler jobs in Swiss time.
#
# Run it in Cloud Shell, in the project of the bucket, from the cloned repository:
#     gcloud config set project <project id>
#     bash deploy/setup.sh
# It asks for the GitHub token (invisible while typing). Running it again is safe:
# everything that exists is updated, not created twice, and an empty answer to the
# token question keeps the stored token. See deploy/README.md.

# -e: stop at the first failing command. -u: an unknown variable is an error.
# -o pipefail: a failing command inside a pipe counts. No `set -x`: it would print the
# commands, and with them the token.
set -euo pipefail

REGION="europe-west6"                 # Zurich: Workflows and Cloud Scheduler both run there
WORKFLOW="gh-dispatch"
SECRET="github-dispatch-token"
RUNNER="gh-dispatch-runner"           # the identity of the Workflow
SCHEDULER="gh-dispatch-scheduler"     # the identity of the Cloud Scheduler jobs
ROLE="ghDispatchStarter"              # custom role: may only START workflow executions
TIME_ZONE="Europe/Zurich"

# The three jobs: name, schedule (Swiss time, summer time included) and the job name
# the Workflow knows. Evening: every 30 minutes from 20:12 to 23:42 (8 tries; the
# Workflow skips 20:12 and 20:42 in summer, when they are before 19:00 UTC). 23:42 is
# after 23:40, so the last try always rebuilds (features/bafu_check.py), and it leaves
# about 18 minutes before midnight for a run of about 5 minutes. Morning: the catch-up
# at 06:17, the last chance of the evening. Monday: the retrain at 07:17, after the
# catch-up and 20 minutes before GitHub's own fallback (06:37 UTC = 07:37 in winter).
JOBS=(
  "feature-evening|12,42 20-23 * * *|evening"
  "feature-morning|17 6 * * *|morning"
  "retrain-monday|17 7 * * 1|retrain"
)

# The message body of a Cloud Scheduler job: the Workflows API wants the argument of the
# execution as a JSON text INSIDE the JSON body, e.g. {"argument": "{\"job\": \"evening\"}"}.
body() {
  printf '{"argument": "{\\"job\\": \\"%s\\"}"}' "$1"
}

# IAM changes need a few seconds to reach every Google server: a binding for a service
# account created a moment ago can fail with "does not exist". Three tries, 10 s apart.
retry() {
  local attempt
  for attempt in 1 2 3; do
    if "$@"; then return 0; fi
    if [ "$attempt" -lt 3 ]; then echo "  (not ready yet, trying again in 10 s)"; sleep 10; fi
  done
  return 1
}

ensure_service_account() {
  local name="$1" title="$2"
  if ! gcloud iam service-accounts describe "$name@$PROJECT.iam.gserviceaccount.com" >/dev/null 2>&1; then
    gcloud iam service-accounts create "$name" --display-name="$title"
  fi
}

store_token() {
  # -r: backslashes stay as typed; -s: nothing is shown while typing.
  local token
  read -r -s -p "GitHub token (github_pat_..., Enter = keep the stored one): " token
  echo
  # Remove line breaks and spaces that a copy and paste can add.
  token="${token//$'\r'/}"
  token="${token//$'\n'/}"
  token="${token// /}"
  if [ -n "$token" ]; then
    # Only a fine-grained token: it is limited to this one repository.
    if [[ ! "$token" =~ ^github_pat_[A-Za-z0-9_]+$ ]]; then
      echo "That is not a fine-grained GitHub token (github_pat_...). Nothing was stored." >&2
      exit 1
    fi
    # printf '%s': no line break is added to the secret (echo would add one).
    printf '%s' "$token" | gcloud secrets versions add "$SECRET" --data-file=- >/dev/null
    echo "  token stored as a new version of $SECRET"
  fi
  unset token
  if ! gcloud secrets versions describe latest --secret="$SECRET" >/dev/null 2>&1; then
    echo "No token is stored yet: run the script again and paste the token." >&2
    exit 1
  fi
}

ensure_job() {
  local name="$1" schedule="$2" job="$3" verb="create"
  local uri="https://workflowexecutions.googleapis.com/v1/projects/$PROJECT/locations/$REGION/workflows/$WORKFLOW/executions"
  if gcloud scheduler jobs describe "$name" --location="$REGION" >/dev/null 2>&1; then
    verb="update"
  fi
  # --max-retry-attempts=0: the Workflow itself retries the GitHub call where that is
  # safe; a second start by Cloud Scheduler could start a second GitHub run.
  # `|| return 1`: this function runs inside `retry` (as the condition of an `if`),
  # where bash switches `set -e` off. Without it a failed create or update would go
  # on to the echo below and count as success (review of 21.12.2026, ShellCheck SC2310).
  gcloud scheduler jobs "$verb" http "$name" \
    --location="$REGION" \
    --schedule="$schedule" \
    --time-zone="$TIME_ZONE" \
    --uri="$uri" \
    --http-method=POST \
    --message-body="$(body "$job")" \
    --oauth-service-account-email="$SCHEDULER@$PROJECT.iam.gserviceaccount.com" \
    --max-retry-attempts=0 \
    --attempt-deadline=180s >/dev/null || return 1
  echo "  $name: $schedule ($TIME_ZONE) -> job $job"
}

main() {
  PROJECT="$(gcloud config get-value project 2>/dev/null)"
  if [ -z "$PROJECT" ]; then
    echo "No project is set: gcloud config set project <project id>" >&2
    exit 1
  fi
  local here
  here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
  echo "Project $PROJECT, region $REGION"

  echo "1. Switch on the APIs"
  gcloud services enable workflows.googleapis.com workflowexecutions.googleapis.com \
    cloudscheduler.googleapis.com secretmanager.googleapis.com iam.googleapis.com logging.googleapis.com

  echo "2. Service accounts"
  ensure_service_account "$RUNNER" "Runs the Workflow gh-dispatch"
  ensure_service_account "$SCHEDULER" "Starts the Workflow gh-dispatch on schedule"

  echo "3. The GitHub token in Secret Manager"
  # A global secret whose data is stored only in Zurich (user-managed replication): the
  # Workflows connector reads global secrets (a regional secret needs another endpoint).
  if ! gcloud secrets describe "$SECRET" >/dev/null 2>&1; then
    gcloud secrets create "$SECRET" --replication-policy=user-managed --locations="$REGION"
  fi
  store_token
  # Only the Workflow's account may read the token, and only this one secret.
  retry gcloud secrets add-iam-policy-binding "$SECRET" \
    --member="serviceAccount:$RUNNER@$PROJECT.iam.gserviceaccount.com" \
    --role="roles/secretmanager.secretAccessor" >/dev/null
  # sys.log in the Workflow needs logging.logEntries.create.
  retry gcloud projects add-iam-policy-binding "$PROJECT" \
    --member="serviceAccount:$RUNNER@$PROJECT.iam.gserviceaccount.com" \
    --role="roles/logging.logWriter" --condition=None >/dev/null

  echo "4. The Workflow"
  # Call logging off and only the basic history: the full call log would print the
  # secret, the detailed history would record it as a variable value.
  gcloud workflows deploy "$WORKFLOW" \
    --location="$REGION" \
    --source="$here/dispatch.yaml" \
    --service-account="$RUNNER@$PROJECT.iam.gserviceaccount.com" \
    --call-log-level=log-none \
    --execution-history-level=execution-history-basic >/dev/null
  echo "  $WORKFLOW deployed"

  echo "5. The right to start it"
  # roles/workflows.invoker can only be given on the whole project, and it can also
  # cancel and read executions. This role can only start one (review of 21.12.2026).
  if ! gcloud iam roles describe "$ROLE" --project="$PROJECT" >/dev/null 2>&1; then
    gcloud iam roles create "$ROLE" --project="$PROJECT" \
      --title="Start workflow executions" --permissions="workflows.executions.create" --stage=GA >/dev/null
  fi
  retry gcloud projects add-iam-policy-binding "$PROJECT" \
    --member="serviceAccount:$SCHEDULER@$PROJECT.iam.gserviceaccount.com" \
    --role="projects/$PROJECT/roles/$ROLE" --condition=None >/dev/null

  echo "6. The Cloud Scheduler jobs"
  # The free tier is 3 jobs per BILLING ACCOUNT (not per project): other jobs listed
  # here, or in other projects of the same billing account, cost 0.10 USD a month each.
  echo "  jobs that exist in $REGION before this step:"
  gcloud scheduler jobs list --location="$REGION" --format="value(name.basename())" | sed 's/^/    /'
  local line name schedule job
  for line in "${JOBS[@]}"; do
    IFS='|' read -r name schedule job <<<"$line"
    retry ensure_job "$name" "$schedule" "$job"
  done

  echo
  echo "Done. Test the whole chain now (after 19:00 UTC; it starts a real run on GitHub):"
  echo "  gcloud scheduler jobs run feature-evening --location=$REGION"
  echo "What the Workflow logged (run numbers, never the token):"
  echo "  gcloud logging read 'resource.type=\"workflows.googleapis.com/Workflow\"' --limit=10"
  echo "Pause or resume a job:"
  echo "  gcloud scheduler jobs pause feature-evening --location=$REGION"
}

# Only when the file is run (bash deploy/setup.sh), not when a test or page.sh loads its functions.
# :- because a test reads the script through eval, where BASH_SOURCE is empty (set -u).
if [[ "${BASH_SOURCE[0]:-}" == "$0" ]]; then
  main "$@"
fi
