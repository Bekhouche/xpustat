# xpustat as a container: the web UI and the Prometheus exporter on one port.
#
#   docker build -t xpustat -f deploy/Dockerfile .
#   docker run --rm -p 9400:9400 --gpus all xpustat                 # NVIDIA: needs the NVIDIA container toolkit
#   docker run --rm -p 9400:9400 --device=/dev/kfd --device=/dev/dri xpustat   # AMD: amd-smi must be in the image
#
# The image holds xpustat and psutil only. The vendor tools come from the
# host driver (nvidia-smi is injected by the NVIDIA runtime); for AMD, base
# the image on rocm/dev-ubuntu-* instead so amd-smi is present.
FROM python:3.12-slim
ARG XPUSTAT_VERSION=
RUN pip install --no-cache-dir "xpustat${XPUSTAT_VERSION:+==$XPUSTAT_VERSION}"
EXPOSE 9400
# --host 0.0.0.0 because the page is reached through the container's port mapping
ENTRYPOINT ["xpustat"]
CMD ["--ui", "--host", "0.0.0.0", "--port", "9400", "--cpu", "-i", "5"]
