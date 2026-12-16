#!/usr/bin/env bash
#
# Shared by build_and_verify_image.sh and push_and_deploy_image.sh, which source this file, so the
# two scripts derive the same image tag and the push can only ever push the image the build made.
#
# The tag is "<git commit>-d<demand model_release>-s<solar model_release>-w<wind model_release>":
# the short hash of the checked-out commit, then the `model_release` from the manifest.json of the
# `primary_substation`, `solar_farm`, and `wind_farm` bundles in the bundles directory. Every refit
# of a bundle raises that bundle's `model_release` by one, so a refit with no code change gets a new tag, and
# the previous image stays available for rollback.

# Print the `model_release` of the bundle directory $1, or exit 2 if the manifest lacks it.
_model_release() {
  local manifest="$1/manifest.json"
  if [[ ! -f "$manifest" ]]; then
    echo "error: ${manifest} not found; pass the bundle directory that holds manifest.json" >&2
    exit 2
  fi
  jq -er '.model_release | select(type == "number")' "$manifest" || exit 2
}

# Print the tag for the bundles directory $1, which holds the `primary_substation`, `solar_farm`,
# and `wind_farm` bundles.
image_tag() {
  # The callers run this function inside a command substitution, which does not inherit set -e,
  # so each command that can fail exits explicitly rather than printing a malformed tag.
  local demand solar wind commit
  demand="$(_model_release "$1/primary_substation")" || exit 2
  solar="$(_model_release "$1/solar_farm")" || exit 2
  wind="$(_model_release "$1/wind_farm")" || exit 2
  commit="$(git rev-parse --short=8 HEAD)" || exit 2
  echo "${commit}-d${demand}-s${solar}-w${wind}"
}
