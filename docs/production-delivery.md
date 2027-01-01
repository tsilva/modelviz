# Production delivery

A successful `CI` run for a push to `main` triggers `.github/workflows/production-delivery.yml`. After CI verification and secret scanning, `vercel-fleet.yml` synchronizes Production settings. The pinned `modelviz.yml` workflow builds the exact commit in GitHub Actions, stages the prebuilt Vercel artifact and requires Sentry, asset and cache checks before promotion. Automatic Vercel Git deployments stay disabled.

Automatic delivery accepts only successful main-push CI from this repository,
for the same SHA as the delivery run and the current head of `main`. The CI
workflow path, immutable repository IDs, run ID and rerun attempt are checked
again against GitHub before secret access. Failed, cancelled, forked, stale or
superseded runs cannot deploy. Manual and secret-change relay dispatches remain
available, but fail immediately if the latest exact-commit CI is not already
successful. CI artifacts and caches are not imported into the trusted sync job.

Infisical remains the source of application secrets. The shared GitHub reader has Viewer access to the assigned production vaults, and the completed rollout requires its server-side OIDC policy to match the exact approved reusable workflow revision, caller repository IDs, owner ID, main branch and Production context. The trusted `apps.json` selects the source vault and destination from the immutable caller repository ID; app files and inputs cannot change that mapping. The reader itself can access all assigned vaults inside the trusted job. The Infisical reader token stays in the trusted job, which sends the allowlisted values only to their configured Production destination. The trusted Vercel broker handles deployment credentials.

The shared [trust contract](https://github.com/tsilva/.github/blob/main/.github/actions/production-delivery/README.md) explains how the SHA-pinned entry points and the immutable OIDC workflow work together. Source/destination mappings, credential handling and boundary tests are maintained centrally; no app code executes in the privileged job.

The workflow does not run on pull requests or forks, export `.env` files, upload secret artifacts, delete secret variables, or change preview/development variables. All required source keys and destination targets are checked before writes. Failed CI or sync prevents deployment. Existing production remains live on failure.

Automatic secret-change delivery uses a standalone Cloudflare Worker with a private GitHub App, independent of application deployments. Each vault's signed General webhook is restricted to `prod`, `/`, and `secrets.modified`. The relay receives event metadata and never fetches application secrets. It verifies raw-body HMACs and timestamps, stores pending routing metadata durably, coalesces bursts and retries dispatches during GitHub outages. A per-repository installation token starts only the fixed entry workflow on `main`. The relay endpoint is `https://production-deployment-relay.tsilva-production-delivery.workers.dev/infisical`. Webhook activation and per-app live verification are required before calling the automatic path operational.

Use **Actions → Production delivery → Run workflow → main** to recover after fixing a failed workflow. A relay acknowledgement confirms durable acceptance, and a GitHub dispatch acknowledgement confirms only that the run was accepted. Neither confirms deployment success. There is no polling schedule. Deployment credentials expire after one year and need rotation before expiry.

Native Infisical syncs are disabled after this workflow has successfully replaced them. Updating a deployment credential in GitHub does not replace application keys in Infisical.

Production delivery classifies public settings through the pinned `configNames` list; all other allowlisted values remain write-only Secrets. Vercel’s Require Separate Values policy stays enabled: real Production secrets must differ from non-production values. Existing variables are updated by their exact Production IDs. A legacy Secret explicitly listed as public configuration is replaced only in Production because Vercel cannot convert it to Config in place; Preview and Development rows are preserved. Provider responses and credential values are never logged. A failed sync holds deployment; rerun delivery after fixing the named key at its source.

## Cloudflare delivery

The prerendered homepage keeps its inline graph for first paint. Only the sealed
Vite bundles, selected brand files and fallback DistilGPT2 graph go to R2 at
`assets-modelviz.tsilva.eu`. Their digest URLs are immutable for one year.
Browser-selected models stay local. Keep the six original graph and image paths available through exact 307
redirects to verified immutable copies. After promotion check the destination,
content type and digest for each path. The homepage sends a preconnect Link for Early Hints.

The embedded graph uses JSON escapes for leading slashes so crawlers do not
mistake node identifiers for links. Keep the two graph prefixes in `robots.txt`
for already discovered URLs. After promotion check the public crawler rules,
parse the inline snapshot and compare it with the original default graph.
The published graph file and application routes stay unchanged.

Cloudflare can cache anonymous HTML at `/` for 24 hours. Browsers revalidate.
Requests with cookies, authorization, query strings or ranges bypass the page
cache. The release probe warms the old version and checks the new release ID,
cache HIT, bypasses and R2 manifest after a verified promotion and purge of
`modelviz.tsilva.eu`. The purge excludes the asset host. Roll back by reverting
the application change through the same delivery workflow. Preserve immutable
objects required by previous deployments.

Keep the four delivery, cache and purge references on the same reviewed shared
commit. The publisher accepts only that workflow revision. Staging also creates
and verifies any missing immutable objects, without purging the production site.

## Staging a prebuilt deployment

Use **Actions → Production delivery → Run workflow → main** with **stage_prebuilt** selected to build and verify a Vercel deployment while production domains keep serving the live release. Leave the option clear for a production delivery.

GitHub Actions seals the source maps from the exact Production build and removes them from the prebuilt deployment. The trusted shared upload job reads the central Sentry upload token from Infisical and confirms that Sentry processed the bundle before Production promotion. The build receives only public Sentry configuration.

## Testing the trusted Sentry uploader

Use **Actions → Production delivery → Run workflow → main** and select
**sentry_upload_canary** after CI passes on the current main commit. This run
uses the existing Infisical OIDC reader to upload a synthetic source map to the
ModelViz project in Sentry. The canary itself skips runtime sync, build and
deployment. Check the logged Debug ID in Sentry's **Artifact Bundles** tab.

## Documentation-only changes

CI still runs on `main`. Before automatic delivery, GitHub compares the candidate
with the previous successful automatic run. Changes confined to Markdown under
`docs/` and the root documentation files listed in the workflow skip deployment.
The check considers both names of a renamed file. Mixed changes, missing history,
divergent commits and comparisons of 300 or more files follow normal delivery.
Manual and secret-change dispatches still require successful CI and bypass this filter.

## Brand artwork

Keep the original brand PNGs in `image-assets/sources/brand/` and their SHA-256 hashes in
`image-assets/provenance.json`. Verify those hashes before regenerating exports.
Keep only the browser exports and supporting metadata in `public/brand/`.
After deployment, check that Vercel Resources lists the generated icons and
social image and contains no PNGs under `/brand/sources/`.
