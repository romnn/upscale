# Changelog

## Unreleased

- **A weight download cut off mid-transfer is no longer cached.** The CLI now refuses a response
  without a `Content-Length` or one that ends short of it, and fetches the file again on the next run.
