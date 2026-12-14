#!/usr/bin/env bash
#
# Shared by build_and_verify_image.sh and push_and_deploy_image.sh, which source this file, so the
# two scripts derive the same image tag and the push can only ever push the image the build made.
#
# The tag is "<git commit>-d<demand model_release>-s<solar model_release>": the short hash of the
# checked-out commit, then the `model_release` from the manifest.json of the demand bundle and of the
# solar bundle. Every refit of either bundle raises that bundle's `model_release` by one, so a refit
# with no code change gets a new tag, and the previous image stays available for rollback.

# Print the `model_release` of the bundle directory $1, or exit 2 if the manifest lacks it.
_model_release() {
  local manifest="$1/manifest.json"
  if [[ ! -f "$manifest" ]]; then
    echo "error: ${manifest} not found; pass the bundle directory that holds manifest.json" >&2
    exit 2
  fi
  jq -er '.model_release | select(type == "number")' "$manifest" || exit 2
}

# Print the tag for the demand bundle directory $1 and the solar bundle directory $2.
image_tag() {
  # The callers run this function inside a command substitution, which does not inherit set -e,
  # so each command that can fail exits explicitly rather than printing a malformed tag.
  local demand solar commit
  demand="$(_model_release "$1")" || exit 2
  solar="$(_model_release "$2")" || exit 2
  commit="$(git rev-parse --short=8 HEAD)" || exit 2
  echo "${commit}-d${demand}-s${solar}"
}
