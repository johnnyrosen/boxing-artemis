##############################
#           BUILD            #
##############################
FROM docker-local-performancecomputing.artifactory.roseninspection.net/ropc:dev as build

ARG maintainer="Artemis Team"
ARG project="Data-Fusion Project"
ARG description="boxing_artemis: Boxing routine package for the Artemis team."

LABEL maintainer=${maintainer} description=${description} project=${project}

ENV PIP_INDEX_URL=https://artifactory.roseninspection.net/artifactory/api/pypi/pypi-all/simple
ENV PIP_TRUSTED_HOST=artifactory.roseninspection.net

ENV VIRTUAL_ENV=/venv
RUN python -m venv $VIRTUAL_ENV
ENV PATH="$VIRTUAL_ENV/bin:$PATH"

WORKDIR /app

COPY src src
COPY pyproject.toml LICENSE ./

ARG BUILD_BUILDID
ARG VERSION_SUFFIX
RUN sed -i s/"\(^version =.*$\)"/"\1\".${BUILD_BUILDID}${VERSION_SUFFIX}\""/ ./pyproject.toml
RUN sed -i s/"\"\""/""/ ./pyproject.toml

RUN python -m pip install --upgrade pip
RUN python -m pip install --timeout 120 -e .

##############################
#           TEST             #
##############################
FROM build AS test

COPY tests tests

# Install dependencies
RUN python -m pip install --timeout 120 -e ".[dev]"

RUN python -m ruff format --check
RUN python -m ruff check
# display all fixme / todo lines, but do not treat them as errors (--exit-zero)
RUN python -m ruff check --select FIX --exit-zero --quiet

# Unit Testing
RUN pytest ./tests --ignore=tests/unit_tests/scripts --cov=src/ --cov-report xml:/app/unit-test-results/coverage.xml --junitxml=/app/unit-test-results/unit-test-results.xml --suppress-tests-failed-exit-code

##############################
#         PACKAGING          #
##############################
FROM build as python-package-build

# unset PYTHONPATH to avoid side effects
ENV PYTHONPATH=""
RUN python -m pip wheel --no-deps --wheel-dir / /app \
    # test the package
    && python -m pip install /*.whl 

##############################
#          PUBLISH           #
##############################
FROM docker-local-performancecomputing.artifactory.roseninspection.net/ropc:dev as production

ENV PIP_INDEX_URL=https://artifactory.roseninspection.net/artifactory/api/pypi/pypi-all/simple
ENV PIP_TRUSTED_HOST=artifactory.roseninspection.net

COPY --from=test /app/unit-test-results /app/unit-test-results

COPY --from=build /venv /venv
ENV PATH="/venv/bin:$PATH"

COPY --from=python-package-build /*.whl /
# install wheel (install without dependencies, all deps should already be installed inside the venv)
RUN python -m pip install --upgrade pip
RUN python -m pip install /*.whl

CMD ["python3"]