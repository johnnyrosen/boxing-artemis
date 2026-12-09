# Introduction 
This package implements components for performing anomaly searches and boxing on profiles.

# Getting Started
1.	Installation process

    Clone the repository

# Install
1. Setup environment

1.1 Virtual environment

    If you want to use a virtual environment, you can use the following command to create it:

    `python -m venv venv`

    Activate the virtual environment:

    - On Windows: `venv\Scripts\activate`
    - On Linux/Mac: `source venv/bin/activate`

1.2 Conda environment
    If you prefer to use conda, you can set up a conda environment as follows:

    `conda create -n boxing_artemis -y python=3.12`

    if you already have created the conda environment and want to clean it up run the command below

    `conda deactivate`

    `conda remove -n boxing_artemis --all`

    Activate the conda environment:

    `conda activate boxing_artemis`

3. Install the local package    

    Install the dev dependencies 
    You should be located in the folder with the `pyproject.toml` file
    
    `python -m pip install -e .[dev]`

    Then run the local installation via 
    
    `python -m pip install -e .`

    or 

    `python -m pip install -e .[ropc]`

    if you want to use the package in an environment with `ropc`.
    
    This allows you to directly import the python package via `import boxing_artemis`.

# Test

After install the package

1.  Run tests

    `pytest tests/unit_tests`

2.  Or run the test with coverage analysis

    `pytest tests/unit_tests --cov=./src`

# Run Docker
1. Build
    
    Use the build script via the following command from the root directory

    `./environment/container/build_image.sh`
