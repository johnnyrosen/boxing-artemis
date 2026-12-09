#!/bin/bash
#
# Helper script for building the Docker image for a component or package.
#

# fail on first error
set -e

# ensure we are inside the script dir
pushd $(dirname "$(realpath "$0")")

function usage {
  echo "Usage:  $(basename "$0")"
  echo ""
  echo "Build the Docker image for this package"
}

IMAGE_NAME=rosen-boxing-artemis-package

# use Azure variable for building the version information, with fallbacks if not available (local builds)
# note: internal packages don't need to be versioned, so they have no VERSION file
BUILD_BUILDID="${BUILD_BUILDID:0}"  # local builds get a 'dev0' tag
BUILD_NUMBER=${BUILD_BUILDNUMBER:-manual}  # local builds don't have a dedicated build number
BUILD_SOURCEBRANCHNAME="${BUILD_SOURCEBRANCHNAME:-local}"  # local builds default to 'local' branch

# Set the version as alpha unless we are building from the master branch
if [ "$BUILD_SOURCEBRANCHNAME" = "master" ]; then
  version_suffix=""
else
  version_suffix="a0"
fi

echo "Build $IMAGE_NAME v$BUILD_BUILDID (build $BUILD_NUMBER, branch $BUILD_SOURCEBRANCHNAME)"

CONTEXT_PATH=$(realpath ../../)
echo "Using context path: $CONTEXT_PATH"

if ! command -v docker &> /dev/null; then
  buildah bud --format=docker -t $IMAGE_NAME \
  --build-arg BUILD_BUILDID=$BUILD_BUILDID \
  --build-arg VERSION_SUFFIX=$version_suffix \
  -f Dockerfile $CONTEXT_PATH

  podman image ls $IMAGE_NAME

  # check image
  echo "Test importing the package"

  podman run --rm $IMAGE_NAME python3 -c "import boxing_artemis"
else
  docker buildx build -t $IMAGE_NAME \
  --build-arg BUILD_BUILDID=$BUILD_BUILDID \
  --build-arg VERSION_SUFFIX=$version_suffix \
  -f Dockerfile $CONTEXT_PATH

  docker image ls $IMAGE_NAME

  # check image
  echo "Test importing the package"

  docker run --rm $IMAGE_NAME python3 -c "import boxing_artemis"
fi

echo "SUCCESS - all builds and tests completed"
