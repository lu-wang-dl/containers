
# # See https://gitlab.com/nvidia/container-images/cuda/-/blob/master/dist/12.6.3/ubuntu2404/runtime/cudnn/Dockerfile
# FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04

FROM databricksruntime/python:16.4-LTS

COPY requirements.txt /databricks/.

RUN /databricks/python3/bin/pip install --no-deps -r /databricks/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu126

RUN /databricks/python3/bin/python -m pip install --force-reinstall --no-cache-dir --no-deps \
            "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.2/flash_attn-2.8.2+cu12torch2.7cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"

# Specifies where Spark will look for the python binary
ENV PYSPARK_PYTHON=/databricks/python3/bin/python3


