#!/usr/bin/env bash
# Based on the Google Cloud documentation: Cloud Run "Deploy a container" and the gcloud
# reference of run deploy, "Allowing public access", "Using WebSockets", "Set maximum
# instances", "Rollbacks", Cloud Run pricing, Artifact Registry "Set up authentication for
# Docker" and the gcloud reference of artifacts repositories create (read on 22.12.2026).
#
# Puts the web page (src/lakegeneva/app/, image Dockerfile.app) on Google Cloud Run: builds
# the image of the current commit, stores it in Artifact Registry, and starts it under a
# public address with an identity that may only read the bucket.
#
# Run it in Cloud Shell, in the project of the bucket, from the cloned repository, after CI
# is green for the commit:
#     git pull
#     gcloud config set project <project id>
#     bash deploy/page.sh
# It asks for nothing and stores no key. Running it again is safe: it deploys the commit you
# are on, so this is also the way to bring a new version online. See deploy/README.md.

# As in setup.sh: stop at the first failing command, at an unknown variable, and at a
# failing command inside a pipe.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Only the helpers retry and ensure_service_account, and REGION (Zurich, where the bucket
# is). setup.sh does nothing when it is read like this (the guard at its end), and the
# main() below replaces its main().
# shellcheck source=deploy/setup.sh
source "$HERE/setup.sh"

SERVICE="lake-geneva-page"            # the name in the public address
IMAGES="web"                          # the folder for the images in Artifact Registry
READER="lake-geneva-page"             # the identity of the page
BUCKET="lake-geneva-temp-data"        # BUCKET in src/lakegeneva/app/reader.py

# Is the page really there, for a visitor without any login? A new service and its public
# right need some seconds to reach every Google server: 12 tries, 5 s apart.
wait_for_page() {
  local url="$1" attempt
  for attempt in 1 2 3 4 5 6 7 8 9 10 11 12; do
    # -f: an error answer such as 403 or 503 counts as a failure.
    if [ "$(curl -fsS --max-time 20 "$url/_stcore/health" 2>/dev/null)" = "ok" ]; then return 0; fi
    if [ "$attempt" -lt 12 ]; then sleep 5; fi
  done
  return 1
}

main() {
  local changes buckets commit registry image url
  # Not `local`: ensure_service_account in setup.sh reads PROJECT too.
  PROJECT="$(gcloud config get-value project 2>/dev/null)"
  if [ -z "$PROJECT" ]; then
    echo "No project is set: gcloud config set project <project id>" >&2
    exit 1
  fi
  cd "$HERE/.."

  # The image gets the name of the Git commit, so everybody can see which code is online.
  # That is only true if no file was changed after the commit.
  # git status on a line of its own: inside the `if`, a failing git status would look like
  # "no changed files". Here it stops the script (review of 22.12.2026).
  changes="$(git status --porcelain)"
  if [ -n "$changes" ]; then
    echo "There are changed files that are not committed. Nothing was deployed." >&2
    exit 1
  fi

  # The bucket must be in the selected project. With another project of mine selected, every
  # command below would work too: the page would be created there, and an account of that
  # project would get the right to read this bucket. So the script asks first, before it
  # changes anything (review of 22.12.2026). The list has only the buckets of the project.
  buckets="$(gcloud storage buckets list --format='value(name)')"
  # -x: the whole line must be equal, -F: the name is plain text.
  if ! grep -qxF "$BUCKET" <<<"$buckets"; then
    echo "The bucket $BUCKET is not in the project $PROJECT. Nothing was changed." >&2
    echo "Select the project of the bucket: gcloud config set project <project id>" >&2
    exit 1
  fi

  commit="$(git rev-parse HEAD)"
  registry="$REGION-docker.pkg.dev"
  image="$registry/$PROJECT/$IMAGES/$SERVICE:$commit"
  echo "Project $PROJECT, region $REGION, commit ${commit:0:7}"

  echo "1. Switch on the APIs"
  gcloud services enable run.googleapis.com artifactregistry.googleapis.com iam.googleapis.com

  echo "2. The identity of the page: it may read the files of this one bucket, nothing else"
  # Without --service-account, Cloud Run would use the project's default account, which can
  # have far more rights. A public page must not have them.
  ensure_service_account "$READER" "The public web page (reads the bucket)"
  retry gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
    --member="serviceAccount:$READER@$PROJECT.iam.gserviceaccount.com" \
    --role="roles/storage.objectViewer" >/dev/null

  echo "3. The image of this commit"
  if ! gcloud artifacts repositories describe "$IMAGES" --location="$REGION" >/dev/null 2>&1; then
    # Google's scan for known security problems costs money per image, so it is off here.
    gcloud artifacts repositories create "$IMAGES" --location="$REGION" \
      --repository-format=docker --disable-vulnerability-scanning \
      --description="Images of the web page"
  fi
  gcloud auth configure-docker "$registry" --quiet
  # NO_DEFAULT_ATTESTATIONS: one plain image, without the extra build papers that newer
  # versions of Docker store next to it.
  BUILDX_NO_DEFAULT_ATTESTATIONS=1 docker build -f Dockerfile.app --build-arg "APP_VERSION=$commit" -t "$image" .
  docker push "$image"

  echo "4. The page on Cloud Run"
  # --allow-unauthenticated: public, no login (course requirement: a public web page).
  # --min=0: nobody looks at the page = nothing runs and nothing costs. The first visitor
  #   after a quiet time waits some seconds.
  # --max=1: the limit of the costs, for the whole service (--max-instances would only limit
  #   each version of the page by itself; review of 22.12.2026). An open browser tab holds a
  #   connection, and Google counts the time as long as at least one tab is open. With one
  #   instance, ten open tabs cost the same as one. All visitors also share one cache of the
  #   bucket files.
  # --concurrency=80: up to 80 connections at the same time (one per open tab, and a few
  #   short ones while the page loads).
  # --memory=512Mi: 15 open tabs used 175 MiB (measured on 22.12.2026).
  # --timeout=3600: Cloud Run cuts every connection after this time (3600 s is the longest),
  #   and the browser then connects again. With the usual 300 s, this happened every 5 minutes.
  gcloud run deploy "$SERVICE" \
    --region="$REGION" \
    --image="$image" \
    --service-account="$READER@$PROJECT.iam.gserviceaccount.com" \
    --allow-unauthenticated \
    --port=8080 \
    --cpu=1 --memory=512Mi \
    --min=0 --max=1 \
    --concurrency=80 \
    --timeout=3600 \
    --quiet
  # All visitors to the version just deployed. Normally they are there already. But after a
  # rollback by hand, Google keeps sending them to the chosen older version, and the check
  # below would get its "ok" from that one (review of 22.12.2026).
  gcloud run services update-traffic "$SERVICE" --region="$REGION" --to-latest --quiet

  echo "5. Is it there?"
  url="$(gcloud run services describe "$SERVICE" --region="$REGION" --format='value(status.url)')"
  if ! wait_for_page "$url"; then
    echo "The page does not answer at $url . The last lines it logged:" >&2
    echo "  gcloud run services logs read $SERVICE --region=$REGION --limit=50" >&2
    exit 1
  fi
  echo
  echo "Done. The page is online, for everybody: $url"
  echo "Open it once and look: the health check above does not read the bucket."
  echo "Take it offline (after the course):"
  echo "  gcloud run services delete $SERVICE --region=$REGION"
}

# Only when the file is run (bash deploy/page.sh), as in setup.sh.
if [[ "${BASH_SOURCE[0]:-}" == "$0" ]]; then
  main "$@"
fi
