# Wikimedia Source and License Review

## Status

The repository has provenance records for all 160 downloaded images. The actual authors and licenses have **not yet been verified**. Do not claim license verification or public/commercial reuse permission until this checklist is completed.

## Structural evidence

- 160 provenance records in `data/images/sources.json`
- 160 page URLs
- 160 unique Commons file pages
- 160 placeholder `license_note` fields

## Review process

1. Open every page URL listed in `data/images/sources.json`.
2. Record the author/creator.
3. Record the exact license name and URL.
4. Record whether attribution is required and copy the required attribution text.
5. Confirm that reuse is permitted for the intended submission/publication purpose.
6. Replace placeholder provenance handling with structured author/license fields.

## Submission note

Until the review is complete, describe the images as downloaded from Wikimedia Commons and state that individual licenses still require verification.

## Automated Commons review status

- 160 provenance records exist.
- 90 records now contain structured author/license metadata retrieved from the Wikimedia Commons API.
- 70 records could not be verified automatically and require manual Commons-page review.
- License report: `data/images/license_report.csv`.
- Detailed machine-readable report: `data/images/license_report.json`.

The 90 verified records include CC BY 2.0, CC BY-SA 2.0/3.0/4.0, CC BY 4.0, CC0, and Public domain entries.
Do not claim complete individual license verification until all 70 unverified records are reviewed manually.

## Final Commons review status

- 160 provenance records exist.
- 160 records now have machine-readable license metadata.
- 90 records were resolved through the Wikimedia Commons API.
- 70 records were resolved through direct Commons page HTML extraction.
- License report: `data/images/license_report.csv`.
- Detailed report: `data/images/license_report.json`.

The metadata should still be spot-checked before commercial reuse, because exact attribution text varies by source. The project archive records every Commons source page rather than silently treating it as license-free.
