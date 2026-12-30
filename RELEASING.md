# Releasing GWexpy

## Current scope

The publication workflow is `publish-release.yml`. Candidate qualification
dispatches must run from `main`, which the workflow enforces. The v0.2.6
recovery mode runs from its contract-selected protected control tag and
requires the exact Release Owner recovery authorization described below.
Release contracts determine the version-specific validation and publication
policies.

v0.2.5 is published and immutable. v0.2.6 is the selected maintenance release
source and has a registered promotion contract in
`scripts/ci/release_contracts.json`. Its successful publication run is
`40439962941`; post-release reconciliation is separate. The v0.2.6
contract uses the build-once promotion procedure below. Other versions use the
historical path or build-once promotion only when their own contract selects
that behavior. Historical contract entries remain unchanged.

## Beta and RC pre-release path

The Beta and RC publication path accepts canonical PEP 440 tags
`vMAJOR.MINOR.PATCHbN` and `vMAJOR.MINOR.PATCHrcN`. A tag must be annotated,
point to a source commit already on `main`, match `gwexpy/_version.py`, and be
registered in `scripts/ci/prerelease_contract.json`. Each version entry has
`channel` (`beta` or `release-candidate`), a positive `issue_number` for the
Release Owner GO, and the `owner_login` authorized to issue that GO.
The `0.3.0b2` entry registers the `beta` channel, tracking issue
[#1196](https://github.com/tatsuki-washimi/gwexpy/issues/1196), and Release Owner
`tatsuki-washimi`.

The candidate build is available through `workflow_dispatch` on `main` with
`release_mode=prerelease-candidate`, `release_ref` set to the full source commit
on main and `expected_tag` set to the registered Beta or RC tag. The required
`review_evidence` dispatch input is unused for this path; set it to the
repository-relative prerelease contract path. This dispatch only builds and
tests and produces a candidate promotion manifest.

The intended workflow builds one wheel and one sdist, records their SHA-256 values,
installs and smoke-tests both exact distributions on Python 3.11 and 3.12,
creates a GitHub Pre-release from those same files, publishes those files to
PyPI through the existing `pypi` environment and Trusted Publisher workflow,
then downloads the public PyPI files and verifies their hashes against the
build. A Beta uses these distribution and install checks without the formal
release qualification gate. RC candidates run the standard 19-cell installed
package qualification and aggregate the resulting source- and payload-bound
evidence. The DiagGUI and cross-format I/O matrices also run for RC candidates.

After the candidate run completes successfully on its first attempt, download
the `prerelease-promotion-manifest-<source SHA>` artifact and calculate the
SHA-256 of `promotion-manifest.json`. The Release Owner posts the existing
`GWEXPY-RELEASE-GO-v1` record shown below in the configured tracking issue,
using the candidate run ID and the wheel and sdist hashes in the candidate's
`distribution-sha256.json` artifact. The comment must be unedited and newer
than the candidate run and manifest artifact.

Create the annotated release tag on that exact candidate source commit using
the existing `GWEXPY-PROMOTION-v1` tag body documented below, including the GO
comment ID and promotion-manifest hash, then push the tag. The publication job
verifies the registered version, tag, candidate run, artifact archive digests,
distribution hashes, and Owner GO before creating the GitHub Pre-release.
It publishes the verified wheel and sdist to PyPI and compares the public files
with those bytes. A failed or missing GO does not reach either publication job.

Beta development may continue to add features, improve specifications, and
fix defects. At RC, the stable release scope is frozen and changes are limited
to release-blocking fixes as a release-management policy; CI does not enforce
a feature freeze. RC qualification is required for the subsequent stable
release. Conda-forge remains on stable releases, and Zenodo
is deferred until stable publication. Stable tags continue through the
existing version-specific contract and publication path without modification.

PyPI versions are immutable; if a
publication partially uploads a version, do not retry different bytes under
that version. Use the next Beta/RC serial after reviewing the failed run.
Implementing this mechanism does not publish a package or create a tag.

After publication, install this Beta with `pip install gwexpy==0.3.0b2`,
or request the latest available pre-release with `pip install --upgrade --pre gwexpy`.
The date in source release metadata is the planned date. Record actual
publication times from each service after readback.

## v0.2.6 source review evidence v2

The v0.2.6 source review uses three separate AI reviewer executions for
`scientific-data-model`, `documentation`, and `release-security`. Each lane has
its own task context, reviewer identity, execution environment, timestamps,
path ledger, scope digest, findings, report text, and report SHA-256. These
separate executions provide review separation for an individual maintainer;
they are not equivalent to an external research audit or three human reviews.
The Release Owner is the required human approver.
Execution-environment descriptions must be portable and must not include local
absolute filesystem paths; the evidence validator rejects POSIX, drive-letter,
and UNC paths in that field.

The review evidence binds one exact source SHA and the configured Review Base.
Its lane-by-path map must match every changed path between those commits. The
review path ledger then records how each changed file was checked. A scope
digest alone does not mark a path reviewed. The evidence loader recomputes the
SHA-256 from each embedded UTF-8 report before accepting it. Source review
packets may be checked before Owner approval with
`validate_release_review_evidence.py --phase source-review`; candidate
validation uses the default `candidate` phase and requires the Owner approval.
The approved source review packet is copied into the readiness manifest only
after Source Human Approval, within the configured S-to-R allowlist.

Requested model and effort are recorded separately from observed effective
values. A `verified` observation includes the captured evidence record, and the
validator recomputes its SHA-256. The reviewer must assess the evidence source;
the hash detects later edits but does not authenticate the runtime. `unverified`
and `unavailable` are valid explicit states with null effective values and a
statement of the evidence limit. A requested model setting or a reviewer's
self-report never proves the effective model or effort.

Every finding records whether it is required and whether it is resolved,
nonblocking, or unresolved. Required unresolved findings need an explicit
Release Owner risk decision with rationale before candidate evidence validates.
The canonical Source Approval binds the exact Owner risk-decision list by its
SHA-256:

```text
GWEXPY-SOURCE-APPROVAL-v2
version=v0.2.6
source_sha=<40-character-SHA>
scope_sha256=<scientific-data-model-scope-SHA-256>
risk_sha256=<canonical-owner-risk-decisions-SHA-256>
decision=APPROVED
```

The Release Owner does not have to post the Source Approval or the GO by hand.
After the Release Owner has explicitly approved the exact source, or given the
GO for the exact candidate, in a working session, Claude Code may post the
record from the owner's account. The verifiers accept its automatic footer,
`_Generated by [Claude Code](https://claude.ai/code)_` below a `---` line, and
no other addition. A record with this footer shows that the assistant posted
it; GitHub alone does not prove the owner's statement in the session. The
assistant must not post either record without that statement.

This review gate does not replace Candidate Qualification or the separate
Release Owner GO. Prior review reports and approvals remain historical and
cannot be transferred to the new schema or source.

## Change-impact analysis proposal (#820)

The path-aware evidence-reuse work is a proposal, not an active release rule.
`scripts/ci/release_change_impact.py` compares two full commit SHAs and reports
path effect categories, the review lanes covered by the current versioned
contract, proposed impact lanes, and content-tree digests for each current lane
and the scientific product/test/build inputs. Example:

```bash
python scripts/ci/release_change_impact.py \
  --release-tag vX.Y.Z \
  --base <previous-reviewed-full-SHA> \
  --candidate <new-candidate-full-SHA>
```

The command is read-only and advisory. It does not transfer reports, skip a
check, issue Source Approval or Release Owner GO, or authorize publication.
An unmapped path fails closed by reporting every configured lane as affected.
The active versioned contract still requires every configured review lane for
the exact source, a new exact-source Source Approval, candidate qualification
on the exact newly built artifacts, and a separate Release Owner GO bound to
that candidate's run, manifest, and distribution hashes. A different source
commit does not qualify for the same-run finalizer recovery in [#819](https://github.com/tatsuki-washimi/gwexpy/issues/819).

The report distinguishes three common changes:

| Change | Affected review/test input | Evidence that may remain a reuse candidate after formal contract adoption |
| --- | --- | --- |
| Product or scientific-test change under `gwexpy/`, `tests/`, or `benchmarks/` | Scientific input digest changes; the scientific/data-model lane and relevant tests need fresh evidence. | None of the changed scientific evidence. Security or documentation evidence is considered separately by its own unchanged scope digest. |
| Publishing workflow or release-control change under `.github/` or `scripts/` | Release-security scope changes; workflow/static/security checks and its substantive review need fresh evidence. | Scientific test results only if the exact scientific product, test, dependency, and build-input digest is unchanged. Exact candidate artifacts and their qualification are still new. |
| Administrative evidence correction under `docs/developers/plans/` or `docs/developers/reports/` | The current contract still counts the path in its configured lane. The proposal parses structured records and keeps path-specific schema/hash checks; it adds no reviewer lane for structured admin-only data. Public prose changes also affect the documentation build and documentation review. | Scientific results when their complete input digest is unchanged and the prior evidence's source, artifacts, reviewer report hashes, and provenance validate under an adopted contract. |

For example, changing only an audit-manifest YAML file under
`docs/developers/plans/manifests/` changes the current contract's documentation
lane tree digest, but leaves the scientific-input digest unchanged. The report
parses the new YAML syntax; existing path-specific schema and digest checks
remain necessary. The proposed impact lanes do not add a new reviewer for this
admin-only edit, while the current contract still requires its configured
documentation lane. Under today's contract this does **not** transfer the old
Source Approval, candidate qualification, or GO. It only identifies unchanged
scientific evidence as a possible reuse candidate for a future, explicitly
adopted contract. Updating a public `.md` document also requires the relevant
docs build and public-claim review.

An impact report or a BLOCKED finding stops merge/publication eligibility; it
does not stop independent read-only reviewers from completing their assigned
checks and recording findings. Continue those reviews where they can still
provide useful evidence. This report does not replace any reviewer or create a
new review tier. The current release remains governed by its recorded review
and approval rules until the Release Owner explicitly adopts a revised
contract.

## Future build-once candidate and promotion procedure

Use this procedure for v0.2.6 and for any later version whose contract selects
build-once promotion. Complete the configured independent reviews on one
source commit `S`. The configured Source Human Approval must bind that exact
`S`; it is separate from the later Release Owner GO and cannot authorize
publication. An approval for an earlier source commit does not transfer to a
new source SHA. Historical v0.2.6 source approvals, including approvals for
S18 and S20, do not apply to a later source.

The contract's `S`-to-`R` allowlist is exact: `R` may differ from reviewed `S`
only for the contract-allowed approval and evidence updates and existing
release-plan checkbox transitions. Any other source change fails validation.
After `S` approval, freeze package source at exact `R` and the committed
`release_notes/vX.Y.Z.md` before candidate dispatch; the candidate builds that
source, binds the notes digest in its manifest, and tag promotion uses the same
committed notes.

Dispatch the candidate from `main` with the exact full source SHA `R`, expected
tag, and the review evidence path configured by that contract:

```bash
R='<40-character-SHA>'
TAG='vX.Y.Z'
REVIEW_EVIDENCE='path-from-the-selected-contract'
gh workflow run publish-release.yml --ref main \
  -f release_ref="$R" \
  -f expected_tag="$TAG" \
  -f review_evidence="$REVIEW_EVIDENCE"
```

The candidate `verify` job validates the configured `S` approval before build.
Candidate Qualification must pass on the exact source before any release tag or
distribution is published. The candidate run builds the distributions once,
qualifies those bytes, and uploads a promotion manifest after every required
gate succeeds. Wait until
the candidate run is completed with conclusion success, with
`run_attempt: 1`, and the promotion manifest artifact has been uploaded. All
three conditions must hold before you issue the release-owner GO.

The release owner posts the GO to the contract's tracking issue only after
reviewing the completed candidate and manifest. Its exact body binds the
version, source SHA, candidate run ID, promotion manifest SHA-256, and both
distribution SHA-256 values. `promotion_manifest_sha256` is the SHA-256 of the
canonical `promotion-manifest.json` bytes; the GitHub artifact ZIP's API digest
is a separate artifact-metadata check:

```text
GWEXPY-RELEASE-GO-v1
version=<vX.Y.Z>
source_sha=<R-full-SHA>
candidate_run_id=<run-id>
promotion_manifest_sha256=<promotion-manifest-SHA-256>
sdist_sha256=<sdist-SHA-256>
wheel_sha256=<wheel-SHA-256>
decision=GO
```

The GO comment must be authored by the configured release owner, remain
unchanged after creation, and be timestamped after both candidate completion
and manifest artifact upload. Preserve its comment ID.

After GO, create an annotated tag targeting exactly `R`. Its message body must
match the canonical record parsed by `scripts/ci/release_promotion.py`
byte-for-byte in header, field names, order, and values:

```text
GWEXPY-PROMOTION-v1
repository=tatsuki-washimi/gwexpy
tag=<vX.Y.Z>
source_sha=<R-full-SHA>
candidate_run_id=<run-id>
promotion_manifest_sha256=<promotion-manifest-SHA-256>
release_go_comment_id=<comment-id>
```

After substituting the recorded values, create and push the annotated tag only
after the GO has been accepted:

```bash
TAG='vX.Y.Z'
R='<40-character-SHA>'
RUN_ID='<candidate-run-id>'
MANIFEST_SHA256='<promotion-manifest-file-SHA-256>'
GO_COMMENT_ID='<release-GO-comment-id>'
cat > /tmp/promotion-tag.txt <<EOF
GWEXPY-PROMOTION-v1
repository=tatsuki-washimi/gwexpy
tag=$TAG
source_sha=$R
candidate_run_id=$RUN_ID
promotion_manifest_sha256=$MANIFEST_SHA256
release_go_comment_id=$GO_COMMENT_ID
EOF
git tag -a "$TAG" "$R" -F /tmp/promotion-tag.txt
git push origin "refs/tags/$TAG"
```

The tag-push workflow verifies the annotation, target, GO, original candidate
run, and exact workflow ID and path. It downloads the promotion manifest by
its artifact ID from the original candidate run (attempt one) and checks the
API metadata for every manifest-bound payload, sidecar, and gate-evidence
artifact. The GitHub Release job then downloads the manifest-bound payload and
sidecars by their exact artifact IDs from that same candidate run and rehashes
those bytes. It promotes those same candidate bytes without rebuilding or
rerunning candidate qualification.

The candidate workflow uploads the payload, sidecars, aggregate gate evidence,
and promotion manifest with `retention-days: 90`. The finalizer validates every
manifest-bound payload, sidecar, and aggregate evidence artifact against both
API timestamps: `expires_at - run_started_at` must be at least 90 days, and
`expires_at - created_at` must be at least 89 days and 23 hours. This accounts
for GitHub setting `expires_at` relative to the workflow run while also requiring
a minimum remaining lifetime after each artifact is created. At tag time, any
required candidate artifact that is expired, unavailable, or not downloadable by
its recorded ID fails promotion;
an artifact from another run cannot replace it. If a required artifact is lost
before tagging, complete a new candidate qualification and obtain a new
exact-candidate GO bound to that candidate run, manifest, and distribution
hashes before creating a tag.

If only the finalizer fails after every required lane succeeds, rerun the failed
finalizer job in the same candidate run. It reads the first attempt's jobs,
artifact IDs, and original run start time again; it does not rebuild or rerun
qualification. The manifest continues to record `run_attempt: 1`, because that
is the attempt containing the qualified artifacts. A retry may reuse an
existing promotion-manifest artifact only after its API identity, retention,
archive digest, and canonical manifest bytes match the newly verified manifest.
Missing, expired, ambiguous, or changed candidate artifacts still fail closed
and require a new candidate run and exact-candidate approval. Rerunning all
candidate jobs is not the recovery procedure.

Before accepting the GitHub Release, check the exact tag and target `R`,
committed release notes, exact five assets, and downloaded bytes. The asset set
is exactly the manifest's sdist filename, wheel filename,
`distribution-sha256.json`, `LICENSE.sha256`, and `promotion-manifest.json`.
For a pre-existing Release, the recovery path first checks its target, notes,
and every asset that is present against the exact candidate bytes. It uploads
only absent assets from that candidate, without clobbering an existing asset.
Unexpected, incomplete, substituted, or hash-mismatched assets fail closed.
Final readback still requires exactly the five expected assets and their exact
downloaded bytes; the tag and Latest setting are never moved by this recovery.

The publish job starts only after GitHub Release verification succeeds. Before
upload, it compares the exact PyPI version's filenames and SHA-256 values with
the same candidate manifest. Matching files are reported as already published;
only missing original candidate files are sent to the Trusted Publisher. A
partial version also requires a current Release Owner recovery decision on
Issue #797, bound to the candidate run, manifest, and approved file hashes. The
workflow rejects a conflicting or extra PyPI file and never rebuilds or
overwrites a distribution. If the full exact set already exists, the publishing
action is skipped. Afterward the readback job checks exactly two files: the
manifest's wheel and sdist filenames with their exact SHA-256 values. Do not
accept the release until both GitHub and PyPI readbacks pass.
PyPI readback runs without a publishing credential. Transient lookup and
network failures use the existing bounded retry window; an identity or hash
mismatch fails immediately.

## Post-release completion contract

PyPI publication success and post-release completion are separate outcomes.
After successful exact-hash `pypi_readback` in `publish-release.yml`, the
`post-release.yml` starts automatically. Its dispatch inputs are
`release_run_id` and `release_tag`; its automatic `workflow_run` trigger uses
the same exact publication identity resolver. The existing
`post-release-qualification.yml` is a separate
qualification process, not the recurring completion controller.

For backfill, supply the successful publish workflow run ID and release tag.
For v0.2.6 use run `40439962941` and tag `v0.2.6`. Verify the workflow identity,
successful exact-hash readback, tag object and peeled source, promotion manifest,
and distribution hashes before adopting its evidence. Reconcile that existing
run; do not rerun publication, rebuild/reupload, recreate the tag, or edit the
frozen candidate, release notes, or Release payload. Reuse successful
qualification/smoke evidence bound to those exact bytes; a fresh local venv
smoke test is not a new post-release prerequisite. A missing evidence binding
remains explicit rather than being inferred from a green run summary.

### Durable per-version record

Continue the evidence conventions in
[`audit-manifest-v0.2.3-release-closure.yaml`](docs/developers/plans/manifests/audit-manifest-v0.2.3-release-closure.yaml).
The durable source of truth for the recurring process is
`docs/developers/plans/manifests/audit-manifest-vX.Y.Z-post-release.yaml`,
updated on one stable branch per version with at most one active PR and
sequential successor PRs after earlier reviews merge. Historical closure manifests retain
their original schemas and are not rewritten. Workflow artifacts and logs are
evidence inputs, not substitutes for the versioned record.

The controller's machine-readable schema must express these required fields:

- `schema: gwexpy-post-release-v1`, `version`, `recorded_at_utc`: record format,
  package version, and latest record update time.
- `post_release_status`: overall completion status, separate from publication
  success and the PyPI item's status. It is `complete` only when all required
  items are complete; otherwise use the most actionable outstanding state in
  order `blocked`, `retryable_failure`, `pending_review`, `pending_external`.
  This summary never replaces individual item statuses.
- `release`: tag, tag object SHA, peeled source SHA, promotion-manifest SHA-256,
  and exact wheel/sdist filenames and SHA-256 values.
- `publication`: workflow path, successful publish run ID/attempt, readback job
  evidence, and service-reported publication timestamps. Keep candidate source
  dates and tagger timestamps in separate named fields; neither is a proxy for
  a GitHub/PyPI publication timestamp or Zenodo record date.
- `items`: independent named objectives, each with `status`, `actor`,
  `objective`, `evidence` entries (`url`, `sha256`, `observed_at_utc`, and a
  concrete `observation`), `pending_reason`, and `resume_condition`. A hash may
  be null for a service observation that has no byte artifact; URLs and UTC
  observation times still identify its evidence. Non-complete items must state
  what is missing and the event/action that permits resumption.

The five item statuses have distinct meanings:

| Status | Meaning and transition requirement |
| --- | --- |
| `complete` | The item's stated objective has been verified with its required evidence. A workflow starting, a PR opening/merging, or another item's success is insufficient. |
| `pending_external` | Waiting for an external service, channel package, or deployment to become observable; record the actual state, last observation, and next readback condition. |
| `pending_review` | Prepared work or a decision awaits the named human reviewer/owner; record the PR/decision and approval condition. |
| `retryable_failure` | An attempted operation failed transiently; record the failure evidence and bounded retry/resume condition. Retries do not authorize publication or mutation of frozen artifacts. |
| `blocked` | An identity/hash mismatch, invalid evidence, unavailable required capability, or policy conflict prevents safe continuation; record the required repair or owner decision. Repeated retries alone cannot clear it. |

A legacy boolean or `pass`/`fail` value cannot represent all five states; map
only supported evidence explicitly and leave unresolved objectives in the
appropriate non-complete state. Other independent work continues while one
item is pending, failed, or blocked unless it depends on that item.

### Independent objectives and resumption

1. **Public identity and service readbacks.** Verify the exact public tag/source,
   GitHub Release notes and five manifest-bound assets, and exact PyPI version
   filenames/hashes independently. Record GitHub Release URL/ID and timestamp,
   PyPI URL and upload times, and downloaded-byte hashes. Observe Zenodo's
   version-specific record, DOI, version, publication date and archived source
   identity; record missing records as `pending_external` and mismatches as
   `blocked`. Preserve the approved Zenodo date disposition and frozen source
   dates. When the Release Owner has the record's publication date corrected
   after archiving, record a `human_decision` on the `zenodo` item with
   `decision: CORRECT_PUBLICATION_DATE`, `record_id`, `doi`,
   `observed_publication_date` (the replaced date) and `publication_date` (the
   approved date). Later readbacks then accept that one date change; a different
   date, DOI or archive still becomes `blocked`. Readbacks must distinguish
   observed success from a queued integration.
2. **Conda-forge.** Independently record feedstock PR URL/state/checks, recipe
   version/source hash, and actual channel package version/build/hash/upload
   time. PR creation or merge alone is not package availability. Do not assume
   bot timing or bot merge authority. Use `pending_external` while waiting for
   external publication, `pending_review` for human review, and failure states
   where appropriate. This item never blocks otherwise eligible docs work.
3. **EN/JA docs and history.** Once GitHub, PyPI and Zenodo observations have
   been recorded, prepare the separate docs PR, even while conda is pending.
   Verified service evidence supports published claims; a pending Zenodo record
   is described as pending, and an identity conflict blocks dependent claims.
   Update `docs_redesign/release_status.json`, both EN/JA release/history views,
   changelog visibility and relevant roadmap/history summaries together, using
   actual observed conda status. Keep this work separate from frozen release
   source and payload. Reconcile the existing version PR on resume, preserving
   human edits. PR readiness/merge is intermediate evidence; docs completion
   also requires the next objective.
4. **Pages readback.** After human review/merge, use the existing isolated
   `.github/workflows/docs-pages-isolated.yml` publishing path. Record the docs
   source revision, workflow run, artifact manifest/digest and deployed revision.
   Both EN and JA live pages must pass the existing
   `scripts/check_public_docs.py` expected-revision and expected-manifest hash
   checks. A green build, branch push, or merge without live revision/hash
   readback cannot complete docs. Keep deployment wait/failure explicit.
5. **Cleanup assessment.** Use separate items/actors: GitHub Actions assesses
   remote branches for merged ancestry, open PRs and protected refs; a local
   host/maintainer assesses local worktrees, dirty/untracked files and active
   sessions. Actions cannot inspect or remove a user's local worktrees. Each
   item completes on an evidenced retain/remove/no-action assessment; any
   deletion is a separate authorized action. Missing local-host evidence stays
   `pending_external` with a named local-host actor and observation/resume
   condition; use `pending_review` only for an actual owner/reviewer decision.
   Protect release/control tags, candidate evidence and active work.

Resume idempotently by version and exact publication identity: refresh missing
or stale observations and update the existing record/PR without duplicating
work or overwriting human changes. Use normal PR checks and human review.
The stable branch is `post-release/vX.Y.Z`, with at most one active version PR.
After a PR merges, newly verified evidence may open a sequential review PR on
that same branch; identical observations create neither a commit nor a PR.
Closed, unmerged PRs require owner reconciliation before automation resumes.
The daily schedule discovers durable records on the default branch and active
same-repository `post-release/vX.Y.Z` PR branches. It reads those branches as
data and runs only the trusted default-branch controller. Previously accepted
durable publication identity survives temporary artifact/log expiry. Every
resume rechecks the tag/source and immutable Release assets; a mismatch blocks
the affected observer and requires owner review. Service transport failures
remain retryable and do not suppress independent service observations.

`docs_eligible(record)` requires successful GitHub, PyPI and Zenodo record
readback. Zenodo's owner date-disposition decision stays `pending_review`
separately from successful record readback. Neither that outstanding decision
nor conda-forge's feedstock PR/package state prevents Docs preparation. The
`conda_feedstock` and `conda_package` items retain separate states and evidence;
their aggregate appears in `conda.components`. Publication, upload, Zenodo,
source-committer and tagger timestamps are recorded under their own names.
Observers never rewrite CITATION, Zenodo metadata, tags or release assets.
The automatic entry follows the successful publication's exact `pypi_readback`
job. To backfill the existing v0.2.6 publication after this controller lands on
`main`, dispatch only the post-release workflow:

```bash
gh workflow run post-release.yml --ref main \
  -f release_run_id=40439962941 -f release_tag=v0.2.6
```

Manual entries accept any existing successful publication run and final tag.
If its temporary handoff is absent, the resolver binds the exact successful
readback job's logged tag and promotion-manifest hash, then rechecks the
immutable Release and PyPI bytes. Missing handoff and expired/unavailable job
logs block acceptance; neither condition authorizes publication reruns.

Automatic start is allowed; automatic merge is not. A failed readback records
its own status and evidence; it does not authorize artifact deletion, tag
replacement, or automatic package withdrawal. Product corrections follow a
separately approved release process.

## Legacy contract behavior and historical planning records

Contracts without the promotion schema retain their frozen historical
workflow and evidence behavior. Do not use the legacy commands below to run a
future promotion-enabled version.

Candidate dispatch is the default manual mode; it runs qualification and
promotion-evidence checks without publication and must use `--ref main`.
The v0.2.6 recovery mode described above is separately gated by its control
tag and exact Release Owner authorization:

```bash
gh workflow run publish-release.yml --ref main \
  -f release_ref=<existing-final-tag-or-40-character-candidate-sha> \
  -f expected_tag=<final-version-tag> \
  -f review_evidence=docs/developers/plans/manifests/audit-manifest-v0.2.3-release-readiness.yaml
```

For the v0.2.4 candidate, dispatch from `main` with R's full 40-character
SHA and the configured v0.2.4 evidence path:

```bash
gh workflow run publish-release.yml --ref main \
  -f release_ref=<R-full-SHA> \
  -f expected_tag=v0.2.4 \
  -f review_evidence=docs/developers/plans/manifests/audit-manifest-v0.2.4-release-readiness.yaml
```

`R` is the publishing source commit. The readiness evidence names the distinct
reviewed source `S`; validation binds S to R and permits only the evidence
update and existing plan checkboxes transitioning from `[ ]` to `[x]`. A
v0.2.4 candidate run must provide this evidence path.

The former v0.2.5 release plan recorded a planned date and pre-publication
review gates. That planning state was superseded by publication: v0.2.5 is
published and immutable. The earlier date and release-preparation notes are
historical, not active deadlines or instructions for the next release.

The earlier v0.2.5 plan recorded a pre-publication **HOLD**. That status was
superseded by publication. The review source included the release code,
metadata, and workflow changes. The configured scientific/data-model,
documentation, and release-security reviews and separate owner approval were
completed for that version. The approval bound the final `S`, its scope and
disposition digests, and canonical comment tokens. Earlier September review
records did not authorize the published cycle.

The published v0.2.5 source review used the byte-exact empty readiness
placeholder defined by `V025_EMPTY_REVIEW_EVIDENCE_PLACEHOLDER` in
`scripts/validate_release.py`; the coordinator then filled the evidence and
updated existing plan checkboxes in `R`. The source-to-release and publication
checks ran against exact `R` artifacts. These describe completed v0.2.5
history, not open gates for a future version.

The pre-tag environment and Trusted Publisher readbacks recorded in the v0.2.5
plan were completed before its publication. The GitHub-before-PyPI order and
same-`S` qualification are part of that version's history, not open checks for
a future release.

The v0.2.5 contract recorded the historical 74-scenario gate: 62 executable
assertions on exact `R` artifacts and twelve individually approved
dispositions. The dispositions were never counted as runtime passes. This is
release-specific history, not a direction for selecting or qualifying a
future version.

The v0.2.5 scope-selection record documented a decision to defer the
nine-path #584 candidate overlay and optional parallel #588 patch because
their inclusion gates were unmet at the time. The selected plan retained the
R8 serial #588 implementation and all five neutral v9
corrections. The post-selection final `S` authorized review; the recorded
diagnostics did not replace the then-missing performance, broad structural,
and process-tree PSS gates. The canonical release plan records the completed
selection and decision. This record is historical, not guidance for future
versions.

The accepted tag-specific plan, evidence schema/path, review lanes, S-to-R
paths, payload/integration schemas, artifact prefix, and protected refs are defined only in
`scripts/ci/release_contracts.json`.  A syntactically valid SemVer tag that is
not listed there is unsupported and fails closed.  Keep the v0.1.13 entry
unchanged as the historical release contract; add a new entry for each future
release instead of rewriting an older one.

`release_ref` is either an existing annotated final-release tag (strict mode)
or a lowercase 40-character candidate SHA.  Branch names, abbreviated SHAs,
and arbitrary ref expressions are rejected.  Candidate mode requires that the
expected tag does not exist; it verifies package and metadata version
consistency, the contract's source-date policy, and each source date's
calendar validity, but cannot verify a tagger date.

Before pushing a new final tag, run a candidate dry-run against the release
SHA, then create an annotated tag locally.  Verify the tag name, peeled commit
SHA, and complete tag object.  Signed tags are recommended.  Each release
contract selects a `tagger_date_policy`: historical contracts without that
field retain the original tagger-date-equals-metadata rule, while new
contracts explicitly select `independent`.  Under `independent`, the tagger
timestamp is recorded as Git history and is not compared with a planned date
inside the source.

The package version and each present source date in `.zenodo.json`,
`CITATION.cff`, and the `CHANGELOG.md` release heading must remain
unambiguous, syntactically valid, and a real calendar date. Historical
contracts retain their source-date equality rule. v0.2.6 and future contracts
use `source_metadata_date_policy: independent`: the citation date, Zenodo
metadata date, and changelog display date may differ and none asserts the
GitHub Release or PyPI upload timestamp. A planned date does not expire a
qualified candidate. Record GitHub Release and PyPI times from their service
readbacks and Zenodo's date from its record. Do not silently alter candidate
source metadata to make those service dates match.

Zenodo's GitHub integration uses `.zenodo.json` in preference to
`CITATION.cff` when both files exist, so `publication_date` is an external
metadata choice, not merely a local label. For the current Candidate, keep the
source bytes unchanged and explicitly choose in the recovery authorization
whether to correct Zenodo's record after archiving or retain 2026-10-24. For
future releases, decide the `.zenodo.json` date disposition before the
existing Release Owner GO, then verify Zenodo's published record. See
[Zenodo's software metadata rules](https://help.zenodo.org/docs/github/describe-software/)
and its [`.zenodo.json` guide](https://help.zenodo.org/docs/github/describe-software/zenodo-json/).

For v0.2.6, the frozen source records 2026-10-24 in its citation, Zenodo, and
changelog metadata. It remains Candidate source metadata and is not asserted
to be the eventual tagger, GitHub Release, PyPI, or Zenodo publication date.
The v0.2.6 recovery authorization must explicitly decide how the existing
`.zenodo.json` `publication_date` value will be handled, because Zenodo imports
that file when it archives the GitHub Release.

For a new tag push, the strict workflow must pass verify, build, smoke,
version-specific qualification and evidence gates, then create and read back
the GitHub Release before PyPI publication can start. The Release uses the
manifest-bound wheel, sdist, and detached sidecars, and the exact annotated
tag must still resolve to the validated source SHA. An existing Release is
accepted only after exact tag, notes, asset, and downloaded-byte readback; only
missing, manifest-bound assets may be added.

Manual workflow dispatch defaults to candidate qualification and cannot
publish. The v0.2.6 recovery mode is the only exception: it requires dispatch
from the contract-selected annotated control tag, the existing `v0.2.6` tag,
its original successful Candidate run and manifest, the original source
approval and Release Owner GO, and a later exact Release Owner recovery GO.
The recovery graph skips rebuilding and re-running scientific qualification;
it verifies the retained Candidate evidence and downloads only the original
manifest-selected artifact IDs. The workflow must use the existing `pypi`
environment and PyPI Trusted Publisher. No API token, alternate environment,
or new publisher is permitted. The control tag uses the existing `v*` tag
environment rule; all `v0.2.6-recovery-control*` pushes are excluded from
release publication and a workflow dispatch is checked against protected
`main` history. The PyPI-state reconciliation and partial-upload authorization
helpers run from the exact workflow-control revision, while the candidate
source tree supplies only validators that were present when it qualified.

If a controller-only repair is needed after partial publication, keep the
original Candidate, tag, manifest, and package bytes. Merge the narrow repair
under normal `main` protections, select a new immutable control-tag name in the
v0.2.6 contract, and bind the retry to that merge with a fresh canonical
recovery GO. The retry must read back already-published surfaces and only
perform the still-missing publication step; it must not rerun scientific
qualification or rebuild the Candidate.

After publication, confirm the PyPI distribution/version and exact file
hashes, GitHub Release assets and publication timestamp, Zenodo record
metadata, and conda follow-up state before declaring release acceptance.

A v0.2.6 recovery dispatch requires the latest Release Owner record on Issue
#797 to match this exact format. `recovery_pr` is the merged implementation PR;
the control tag must peel to that PR's `main` merge commit. The workflow
verifies this relation through the GitHub pull request API before any public
job can run.

```text
GWEXPY-RELEASE-RECOVERY-v1
version=0.2.6
tag=v0.2.6
source_sha=a1ff8e2f18ef4e599727d6df6fdff61fce7019bd
tag_object_sha=e9f30e6b410d6c599880f741f188f48db4067869
control_ref=refs/tags/v0.2.6-recovery-control-release-readback
recovery_pr=<merged-implementation-PR-number>
candidate_run_id=40161240805
promotion_manifest_sha256=8b517b336d503ebedc1f6ac92070dc73bf9c144b091d01a3b680a80e70f64a8d
sdist_sha256=b67f0335e7fa60fa9af8305912dec136ad1cd6d3cea6db0adb8c438837f9a783
wheel_sha256=3c1552de056ded5f3f934a30f3454133dcf13374e10b0dac0a7ff8ac3d0c2003
tagger_date_policy=independent
source_metadata_date_policy=independent
publication_tip_policy=qualified_candidate_ancestor
existing_candidate=reuse-qualified-candidate
zenodo_date_disposition=correct-after-archive
trusted_publishing=existing-pypi-workflow-environment
publication_decision=GO
```

`zenodo_date_disposition` may instead be `retain-candidate-date`; that
explicitly accepts the Candidate's 2026-10-24 `.zenodo.json` date. The
workflow-dispatch input must match the Owner record. For a `HOLD`, post the
same exact record with `publication_decision=HOLD`; the latest matching Owner
record wins.

## Partial PyPI upload recovery

The strict publish job uploads the wheel and sdist in one action, but PyPI
accepts the files individually. If that job fails after either file appears
on PyPI, stop release acceptance and keep the decision on HOLD. A failed job
is not proof that neither file was published.

The retry preflight automatically reads PyPI's exact-version JSON and checks
its filenames and SHA-256 values against the manifest-bound candidate. It
stages only missing candidate files. Before a partial upload can continue, the
Release Owner must post this exact record on Issue #797; list the approved
missing filenames and hashes in sorted order. A newer bound `HOLD` blocks a
retry, and an approval covering two files can resume after one of those files
has already arrived.

```text
GWEXPY-PYPI-RECOVERY-v1
version=0.2.6
tag=v0.2.6
source_sha=<40-character-source-SHA>
candidate_run_id=<original-candidate-run-ID>
promotion_manifest_sha256=<64-character-manifest-SHA-256>
approved_files=<filename>:<sha256>[,<filename>:<sha256>]
decision=GO
```

1. Record the failed PyPI publisher run ID separately from the original
   `workflow_dispatch` candidate run ID. Record source `R`, the final tag and
   peeled SHA. The failed publisher run does not create payload or sidecar
   artifacts; do not attribute candidate files to that publisher run.
2. From the original candidate run, record the promotion manifest SHA-256 and
   artifact ID, name, and GitHub digest. Use the manifest's artifact records
   to identify the `release-payload-<R>`,
   `release-sidecar-distribution-sha256.json-<R>`, and
   `release-sidecar-LICENSE.sha256-<R>` artifacts. Record the manifest-bound
   payload and sidecar artifact IDs, names, GitHub digests, and sizes, plus
   their run IDs; every one must belong to the original candidate run and
   remain unexpired. Preserve those original candidate artifacts, the detached
   `distribution-sha256.json`, and all gate reports and aggregate evidence.
   Do not move or replace `R` or its tag.
3. Read the PyPI file list for the exact version, including each filename and
   SHA-256 digest (`urls[].filename` and `urls[].digests.sha256` in the PyPI
   version JSON). Compare it with both `files.wheel` and `files.sdist` in the
   original candidate's detached `distribution-sha256.json`, including the
   exact filenames and SHA-256 values. Verify the manifest's source SHA is `R`
   and its hashes match the preserved original candidate payload. Record the
   PyPI response and comparison as recovery evidence. Any unknown file,
   mismatched hash, or uncertain artifact identity keeps the release on HOLD
   for investigation.
4. If exactly one distribution is present with the expected hash, require an
   explicit reviewed release-owner decision before any attempt to upload the
   missing distribution. A completion, if approved, may use only the missing
   file from that verified original candidate payload; record the approval,
   upload method, and resulting PyPI filename/hash readback. Keep acceptance on
   HOLD until both expected files and hashes are present and the remaining
   release checks are complete. If those bytes cannot be recovered and
   verified, keep the version on HOLD and decide the next release path with the
   release owner.

Normal successful closure requires exactly two PyPI files: the manifest's
wheel and sdist with their exact filenames and SHA-256 values. This remains
the closure rule after an approved partial-upload recovery; a missing final
file or any extra file keeps acceptance on HOLD.

Do not rerun the strict publish job before the explicit missing-file recovery
decision above. After the Release Owner authorizes the exact missing candidate
file hashes, rerun only the failed tag workflow job. Its preflight rechecks
PyPI, stages only currently missing files from the manifest-bound payload, and
uses the existing Trusted Publisher. A new candidate dispatch builds a
different payload and cannot repair a partial publication for this candidate.
Do not rebuild the missing file or use `skip-existing` to substitute a fresh
distribution. Neither action proves that the published wheel and sdist came
from the same qualified run.

## Frozen source, payload, and evidence

Candidate Qualification runs the frozen-tip validator. It loads the exact
expected tag's `protected_refs` from the release contract and requires every
fetched `origin/<protected-ref>` tip to equal the validated 40-character
source SHA at qualification time. A missing protected-ref fetch or any moved
tip at that point fails closed.

Publication validates the qualified source against the same protected
histories. Historical contracts retain their exact-tip publication rule.
Contracts using `qualified_candidate_ancestor` require the candidate to
remain an ancestor of every protected branch, but allow ordinary fast-forward
advances after qualification. Missing history, a force-updated ref that no
longer contains the candidate, or a tag that peels to another source SHA still
fails closed. New contracts must declare the source-metadata-date,
tagger-date, and publication-tip policies.

The PyPI upload artifact is a fresh `release-payload-<source-sha>` directory
containing exactly one normalized wheel and one sdist.  `LICENSE.sha256` and
the distribution SHA-256 manifest live only in the separate
`release-sidecars-<source-sha>` artifact.  Smoke tests select the manifest's
exact filename and reject missing, extra, symlinked, non-regular, substituted,
or version-mismatched payload files.  The publish job downloads the payload
artifact only.

The four required smoke reports are named exactly
`python-3.11-wheel.json`, `python-3.11-sdist.json`,
`python-3.12-wheel.json`, and `python-3.12-sdist.json`.  Their collector
accepts only typed release facts (not logs, URLs, credentials, or raw review
text) and emits a single allowlisted aggregate artifact whose name is selected from the exact release contract:
`v0113-integration-evidence-<40-character-source-sha>`,
`v0114-integration-evidence-<40-character-source-sha>`, or
`v020-integration-evidence-<40-character-source-sha>`, or
`v022-integration-evidence-<40-character-source-sha>`, or
`v023-integration-evidence-<40-character-source-sha>`, or
`v024-integration-evidence-<40-character-source-sha>`, or
`v025-integration-evidence-<40-character-source-sha>`.  It is retained for
90 days.  Record its artifact ID, API digest, `created_at`, and
`expires_at` in UTC; acceptance requires
`expires_at - created_at >= 90 days - 5 minutes`.
Repository retention policy may cap the configured duration, and run/artifact
deletion or expiry invalidates the evidence.

For legacy contract runs, the measured `90 days - 5 minutes` threshold above
applies to the legacy integration aggregate. Legacy artifact uploads request
`retention-days: 90`, but the legacy contracts specify no corresponding
measured minimum for the payload, sidecars, individual cell reports, or
qualification aggregate. Record each legacy artifact's actual API timestamps
and expiry separately; do not claim that the integration threshold was
verified for every legacy artifact. These historical legacy checks do not
change the separate 90-day retention and tag-time availability requirements
for future promotion contracts described above.

For v0.2.2, the historical same-build qualification also used a 19-cell
matrix. Every cell verified `distribution-sha256.json` before installation
and emitted its source SHA, version, and wheel/sdist digests. The historical
aggregate is named
`v022-qualification-evidence-<40-character-source-sha>`.

For v0.2.3, the same 19 named cells additionally record JUnit outcomes and
bind optional skips to the reviewed baseline in
`scripts/ci/v023_qualification_expected_skips.json`. A new or changed skip is
a release HOLD. The `qualification_evidence` job rejects a cell, digest,
source, payload, or skip mismatch and writes
`v023-qualification-evidence-<40-character-source-sha>`.
For both releases, the publish job depends on the version-specific
qualification aggregate as well as the four-cell smoke aggregate, so it
cannot publish a payload different from the qualified bytes.

Legacy Terra-format review evidence is advisory orchestration metadata, not
identity proof, legal approval, or publication authorization. It contains the
reviewed commit, canonical `git ls-tree -r -z --full-tree` scope digest,
sanitized finding IDs, and verdict only; raw reports are not collected. This
legacy format is not used for v0.2.6, whose v2 source-review evidence is
described above. Human approval and protected-environment controls remain the
only publication authorization.

The coordinator-owned path selected for the expected tag by
`scripts/ci/release_contracts.json` is the sole release-gate review-evidence
path for tag runs.  For v0.1.14 it is
`docs/developers/plans/manifests/audit-manifest-v0.1.14-release-readiness.yaml`;
for v0.2.3 it is
`docs/developers/plans/manifests/audit-manifest-v0.2.3-release-readiness.yaml`.
At source commit `S`, the v0.2.3 source-preparation form deliberately starts
with the configured schema and an empty `entries` array, so it establishes the
review scope path but does not authorize a release. The executable gate rejects
that placeholder. Only the coordinator may replace it in `R` after all three
same-candidate lane reviews are `APPROVED`.

For v0.2.3, `S` and `R` must be distinct commits. Before accepting the allowed
`S..R` delta, the validator reads the configured evidence path directly from
`S` and requires the byte-exact empty placeholder. Validation fails closed if
the placeholder is absent, already populated, malformed, or contains extra YAML.

For v0.2.4, the frozen review baseline is the peeled v0.2.3 source
`75d3d1a89ebc8942af1f3228152fea99d2d3420e`. Before accepting review evidence,
the validator compares that baseline with S and requires every changed path to
be covered by at least one configured lane. Rename detection is disabled for
this path inventory so both the old and new names are checked. The
scientific/data-model lane scope is exactly the contract value
`["gwexpy", "tests/io"]`.

The v0.2.4 readiness JSON has exactly three top-level keys: `schema`, `entries`,
and `human_approval`. The human object has exactly `approver_login`, `role`,
`reviewed_commit`, `scope_paths`, `scope_digest`, `timestamp_utc`, `verdict`,
and positive integer `comment_id`. It binds approval to S and the configured
scientific/data-model lane's paths and tree digest. The required values identify
`approver_login: tatsuki-washimi`, `role: release-owner`, and
`verdict: APPROVED`.

The comment referenced by `comment_id` must exist through the GitHub Issues
Comments API. The workflow supplies `GITHUB_TOKEN` with `issues: read` to the
following command. It derives S from the evidence and checks the API author,
exact UTC `created_at`, that `updated_at` equals `created_at`, and the canonical
body without printing its raw text:

```bash
python control/scripts/ci/verify_release_human_approval.py \
  --repo-root source \
  --expected-tag "$EXPECTED_TAG" \
  --repository "$GITHUB_REPOSITORY" \
  --evidence "$REVIEW_EVIDENCE"
```

The comment body must consist of these four lines, with S and the scope digest
filled in:

```text
GWEXPY-RELEASE-APPROVAL v0.2.4
S: <40-character-reviewed-SHA>
SCOPE: <64-character-scientific-data-model-scope-digest>
VERDICT: APPROVED
```

On tag pushes, `release_contract.py --review-evidence-path v0.2.4` prints the
canonical readiness path for the source validator and human approval verifier.
On manual dispatch, pass that same path as `review_evidence`. The selected
metadata date is 2026-09-26 UTC. If publication slips to a later UTC date,
update the release metadata and repeat review and qualification against a new S.

The v0.2.5 review baseline is peeled v0.2.4 source
`522e52a082925da4dd37966d82a7616bdd2a5248`. Its review scope, distinct
S-to-R transition, empty placeholder, and human approval use the v0.2.4
rules with v0.2.5 schemas and approval comment token
`GWEXPY-RELEASE-APPROVAL v0.2.5`. The release workflow requires four
independent qualification aggregates for v0.2.5: four smoke cells, 19
qualification cells, four DiagGUI cells, and eight cross-format I/O cells.
Each I/O cell validates the same-run two-file payload SHA-256 manifest and records
`backend_presence` for `zarr`, `xarray`, and `netCDF4`: all absent in base
cells and all present in optional cells. Candidate and tag runs may build
different bytes, but each run must use exact source R and an internally
consistent payload. A separate historical audit gate requires 62 executable
scenario assertions on each exact installed artifact and twelve individually
approved applicability or retained-behavior dispositions. Those twelve never
count as runtime passes. The publish job depends on all four qualification
aggregates and the historical gate.

The selected evidence file must contain
exactly one top-level `review_evidence_json: |` block whose content is the
strict JSON review-evidence schema; no YAML text is allowed outside that block,
and duplicate JSON keys are rejected.  The document is size-bounded, `model`
and finding IDs are short identifiers, and `effort` is an allowlisted value so
the S-to-R evidence commit cannot carry raw review prose in approved fields.
Manual dispatches may name that same repository-relative path explicitly.  The
reviewed commit is `S`, while the validator binds it to `R` only when the
`S..R` diff contains only the tag-specific coordinator paths allowlisted in
the same contract.  Any plan
delta must be byte-identical except for existing checkbox transitions from
`[ ]` to `[x]`; frozen-tip validation happens only after this binding.

## Locked release build toolchain

`requirements/release-build.txt` is the Ubuntu/CPython 3.11 release-builder
lock. Generate it from a disposable Python 3.11 environment with:

```bash
CUSTOM_COMPILE_COMMAND='PIP_CONFIG_FILE=/dev/null pip-compile --no-config --generate-hashes --allow-unsafe --pip-args=--only-binary=:all: --index-url=https://pypi.org/simple --output-file=requirements/release-build.txt requirements/release-build.in' \
PIP_CONFIG_FILE=/dev/null pip-compile --no-config --generate-hashes --allow-unsafe \
  --pip-args='--only-binary=:all:' \
  --index-url=https://pypi.org/simple \
  --output-file=requirements/release-build.txt \
  requirements/release-build.in
```

`CUSTOM_COMPILE_COMMAND` keeps the generated header accurate; pip-tools 7.5.3
can otherwise record a default-false `--no-index` option in the comment even
when the resolver uses the explicit PyPI index. `--no-config` disables
pip-tools project configuration, and `PIP_CONFIG_FILE=/dev/null` disables pip
configuration for this resolution.

The input pins `pip`, `build`, `twine`, `setuptools`, and `wheel`, and requires
the Certifi security fix at `2026.10.19` or later. Include every transitive
dependency and review the exact versions and SHA-256 hashes before replacing the
file. The workflow installs it with
`python -m pip install --require-hashes -r requirements/release-build.txt`
and builds with `python -m build --no-isolation`; it must never substitute a
floating `pip install --upgrade pip build twine` command.

Changing this lock invalidates the release artifact, all four smoke results,
the evidence aggregate, and the advisory review.  Regenerate the artifacts and
repeat the complete release review against the new source SHA.

## Where the trust boundary actually is

The `verify` job checks out two trees: the workflow revision (`control`) and
the revision under test (`source`).  That separation keeps the validator from
grading its own working tree, and it pins the source to an exact SHA that
`build`, `smoke`, and `publish` all reuse.

**The dual checkout is not, by itself, protection against a modified tag
revision.** Candidate qualification dispatches run from protected `main`.
v0.2.6 recovery dispatch is bound to the exact contract-selected annotated
control tag; the workflow checks that its commit is the workflow revision and
an ancestor of protected `main`. A normal *tag push* uses the tag's own
`github.workflow_sha`, so the release-tag creation and integrity rulesets
remain part of the trust boundary. Do not read the two checkouts as a
protected-controller architecture.

What actually bounds that risk is configured outside this repository, and
must be verified by readback before every release.  Keep two categories
apart: what configuration *enforces*, and what people merely *agree to do*.

### Enforced by configuration

Each of these is a setting whose state can be read back from an API and
recorded.  If a readback does not show it, it is not in effect.

- **Protected release tag rulesets** — `release-tags-create-admin-only` and
  `release-tags-integrity` on `refs/tags/v*`, restricting who may create a
  release tag and enforcing the final-release SemVer pattern.
- **Tag creation permission** — only admins may create `v*` tags, so an
  arbitrary contributor cannot start a publishing run at all.  This is the
  `creation` rule on `release-tags-create-admin-only`, whose `bypass_actors`
  list *is* the set of permitted creators rather than a set of exceptions.
- **Tag update and deletion restriction** — the `release-tags-integrity`
  ruleset must include the `update`, `deletion`, and `non_fast_forward`
  rules **and carry no bypass actors**.  Only then does a published tag
  actually become immutable, so that a verified SHA cannot be swapped after
  the fact.
- **GitHub Environment protection** — the `pypi` environment permits `v*`
  tags only, denies branch deployments, and gates the publish job.
- **PyPI Trusted Publisher binding** — bound to `publish-release.yml`
  specifically, so no other workflow in this repository can mint a token.
- **Exact SHA validation** — `validate_release.py` resolves the release ref
  to a 40-character SHA and rejects branch names, abbreviated SHAs, and
  arbitrary ref expressions; `build`, `smoke`, and `publish` then consume
  that SHA rather than the ref.

### Operational rules, not enforced

These depend on maintainer discipline.  They are worth stating, but they
must not be counted as controls when assessing the boundary.

- **Never retarget a published release tag.**  Until the `update`,
  `deletion`, and `non_fast_forward` rules above are actually present in the
  ruleset readback, tag immutability is a rule maintainers follow, not a
  guarantee the platform provides.
- **Run the candidate dry-run before tagging**, and read the result rather
  than assuming it.

A release is only as protected as the weakest of the *enforced* controls.
Treating the workflow file, or an unenforced operational rule, as the
boundary would overstate the guarantee.

### Readback commands

Record the full response of each in the release audit manifest:

```bash
gh api repos/:owner/:repo/rulesets
gh api repos/:owner/:repo/rulesets/<RULESET_ID>
gh api repos/:owner/:repo/environments/pypi
```

An empty `rulesets` response means no tag protection exists at all; in that
state every bullet under "Enforced by configuration" that names a ruleset is
unmet, regardless of what this document says.

`rules[].type` alone is not sufficient evidence.  A ruleset can carry exactly
the right rules and still constrain nothing, so the detail response must be
checked on every one of the following before a tag is pushed.

These three are required identically on **both** rulesets:

| Field | Required value | Why it matters |
|---|---|---|
| `enforcement` | `active` | `evaluate` and `disabled` report violations without blocking them, so the rules never take effect. |
| `target` | `tag` | A ruleset targeting branches does not constrain tag operations at all. |
| `conditions.ref_name.include` | `refs/tags/v*` | A different pattern leaves release tags outside the ruleset. |

The remaining two fields are **not** shared, and the correct `bypass_actors`
state is the opposite in each ruleset.  A `creation`, `update`, or `deletion`
rule does not forbid its operation outright — it restricts that operation to
the actors listed in `bypass_actors`.  So "a bypass entry is a finding" is
right for one of these rulesets and wrong for the other, and applying it
uniformly misreads one of them every time:

| Ruleset | Required `rules[].type` | Required `bypass_actors` |
|---|---|---|
| `release-tags-create-admin-only` | `creation` | Exactly the actors permitted to create a release tag, enumerated. An empty list here means *no one* — not even an admin — can create a `v*` tag, so the release cannot be published at all. |
| `release-tags-integrity` | `update`, `deletion`, `non_fast_forward` | Empty. Any actor listed here may move or delete a published release tag, which is exactly the immutability this ruleset exists to provide. |

### `tag_name_pattern` is not available on this repository

An earlier revision of this document listed `tag_name_pattern` as a fourth
required rule on `release-tags-integrity`. It cannot be configured here: the
API rejects the rule type with `422 Validation Failed / Invalid rule
'tag_name_pattern'` regardless of the parameters supplied (verified 2026-08-08
against four payload shapes while preparing v0.1.13). The repository is
user-owned; the REST reference documents the type, but this repository cannot
accept it. Do not record its absence as a configuration defect, and do not
treat a readback without it as a failed check.

What enforces the release tag name instead:

- `release-tags-create-admin-only` already restricts creation of any
  `refs/tags/v*` to the enumerated bypass actors, so an arbitrary contributor
  cannot create a release tag of any name.
- `scripts/validate_release.py` applies the same final-release SemVer regex
  (`RELEASE_TAG_PATTERN`) to `expected_tag`, which on a tag push is
  `github.ref_name`. A malformed tag fails the `verify` job, so `build`,
  `smoke`, and `publish` never run and nothing is published.
- The `pypi` environment permits deployment only from `v*` tags.

The residual gap is cosmetic: a permitted creator can create a badly named
`v*` tag, which then fails CI and publishes nothing.

For each entry that legitimately appears on `release-tags-create-admin-only`,
record `actor_type`, `actor_id`, and `bypass_mode`.  `bypass_mode` is what
decides whether the bypass applies unconditionally, and the `pull_request`
mode available to branch rulesets does not exist for tags, so an entry that
looks gated on a branch ruleset is not gated here.

A non-empty `bypass_actors` on `release-tags-integrity` is a break-glass
exception, not a working configuration.  If one is present, record it as
weakening tag immutability — with the actor, the reason, and when it will be
removed — and do not report the "Immutable tag operation" property as held
while it stands.

Read `environments/pypi` back for the same reason: confirm the deployment
branch/tag policy actually restricts to `v*` tags and denies branch
deployments, rather than assuming it from the environment's existence.

The PyPI Trusted Publisher binding is not readable through the GitHub API.
Confirm it in the PyPI project's publishing settings: the binding must name
`publish-release.yml`, and the former `release.yml` binding must be absent.
Record both observations, including the absence, in the audit manifest.

## Publisher rotation and protection recovery

The former `release.yml` Trusted Publisher binding must be removed before the
binding for `publish-release.yml` is added.  A tag on an old commit can still
start the historical workflow, but it cannot obtain a PyPI token after that
old binding has been removed.

The `pypi` environment permits `v*` tags only and does not permit branch
deployments.  The `release-tags-create-admin-only` and
`release-tags-integrity` rulesets use target selector `refs/tags/v*`.

The final-release SemVer restriction

```text
^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$
```

is enforced by `scripts/validate_release.py`, not by the ruleset -- see
"`tag_name_pattern` is not available on this repository" above.

`release-tags-integrity` must carry the `update`, `deletion`, and
`non_fast_forward` rules, with an empty `bypass_actors`.  Without those rules
the ruleset does not constrain whether an existing tag can be moved or removed;
with a bypass actor it names the operations but still permits them for that
actor.  In either case the "Immutable tag operation" property claimed above
does not hold.

`release-tags-create-admin-only` is the mirror image: its `creation` rule is
what makes tag creation an enumerated permission, so its `bypass_actors` must
list every actor allowed to create a release tag.  Leaving it empty locks out
the release itself.

Record both ruleset IDs and their GET responses in the release audit manifest.
The current IDs, read back on 2026-08-08 while preparing v0.1.13:

```text
release-tags-create-admin-only: 20117036
release-tags-integrity: 20117136
```

For an emergency recovery, first save the current ruleset JSON, then disable
the affected ruleset through the GitHub ruleset API.  Delete it only when
recreation is required; restore the saved configuration and read it back before
resuming releases.  Never delete or retarget an already published release tag.
