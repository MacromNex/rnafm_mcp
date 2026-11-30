FROM condaforge/miniforge3:24.11.3-2

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# Single env (/app/env) holding both the MCP server and the RNA-FM model stack.
# PyTorch CUDA wheels bundle their own CUDA runtime; run with `--gpus all`.
RUN mamba create -y -p /app/env python=3.10 pip && mamba clean -afy
RUN /app/env/bin/pip install --no-cache-dir \
      torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
RUN /app/env/bin/pip install --no-cache-dir \
      fastmcp==2.14.1 "mcp<2" pydantic-settings ptflops loguru numpy pandas scipy scikit-learn biopython tqdm

# RNA-FM source (imported from repo/RNA-FM by scripts/lib/utils.py), pinned commit
ARG RNAFM_COMMIT=348951516e0963d22bbb33b3c9fc18c89081d38e
RUN git clone https://github.com/ml4bio/RNA-FM /app/repo/RNA-FM \
    && git -C /app/repo/RNA-FM checkout ${RNAFM_COMMIT} \
    && rm -rf /app/repo/RNA-FM/.git

# Bake RNA-FM / mRNA-FM / SS-ResNet weights (authors' HF mirror; the CUHK URL returns 403)
# into the torch hub cache, under the filenames fm/pretrained.py looks for.
ENV TORCH_HOME=/opt/torch
ARG HF=https://huggingface.co/cuhkaih/rnafm/resolve/main
RUN mkdir -p /opt/torch/hub/checkpoints && cd /opt/torch/hub/checkpoints \
    && wget -q --tries=3 -O RNA-FM_pretrained.pth ${HF}/RNA-FM_pretrained.pth \
    && wget -q --tries=3 -O file_mRNA-FM_pretrained.pth ${HF}/mRNA-FM_pretrained.pth \
    && echo "5b5d7d87b37c291ef42c140ef9edf7aea29f255fa2a4fd435f776c52e93d5e99  RNA-FM_pretrained.pth" | sha256sum -c - \
    && wget -q --tries=3 -O RNA-FM-ResNet_PDB-All.pth ${HF}/SS/RNA-FM-ResNet_PDB-All.pth \
    && echo "413324520d35f00bf5419a85033b18e11eb57bc1356a752660f8d75d3ef7624f  file_mRNA-FM_pretrained.pth" | sha256sum -c - \
    && echo "bc9df2111ae6ba95b373641ed1ab35ef4fa8b4cd0f8d21065a55450f575fe15d  RNA-FM-ResNet_PDB-All.pth" | sha256sum -c -

COPY --chmod=a+rX src/ ./src/
COPY --chmod=a+rX scripts/ ./scripts/
COPY --chmod=a+rX configs/ ./configs/
COPY --chmod=a+rX examples/ ./examples/

RUN mkdir -p /app/jobs /app/results /app/tmp \
    && chmod a+rwx /app/jobs /app/results /app/tmp

ENV HOME=/tmp \
    PYTHONUNBUFFERED=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    PATH=/app/env/bin:$PATH
ENTRYPOINT []
CMD ["/app/env/bin/python", "src/server.py"]
