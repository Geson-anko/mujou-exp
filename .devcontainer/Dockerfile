FROM mcr.microsoft.com/devcontainers/base:ubuntu-24.04

# Optional UID/GID alignment for fleet hosts (e.g. CIFS/bind mounts owned by uid 20001).
ARG USER_UID=1000
ARG USER_GID=1000

# Development tools. gh comes from GitHub's apt repository (Ubuntu's is old).
# build-essential provides gcc/g++ for Triton / torch.compile Inductor kernels.
RUN curl -fsSL https://cli.github.com/packages/githubcli-archive-keyring.gpg \
        -o /usr/share/keyrings/githubcli-archive-keyring.gpg \
    && echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/githubcli-archive-keyring.gpg] https://cli.github.com/packages stable main" \
        > /etc/apt/sources.list.d/github-cli.list \
    && apt-get update \
    && apt-get install -y --no-install-recommends build-essential gh git tmux ripgrep jq \
    && rm -rf /var/lib/apt/lists/* \
    && if [ "$USER_GID" != "1000" ]; then groupmod -g "$USER_GID" vscode; fi \
    && if [ "$USER_UID" != "1000" ]; then usermod -u "$USER_UID" -g "$USER_GID" vscode; fi \
    && chown -R "${USER_UID}:${USER_GID}" /home/vscode

# uv manages Python (3.14t from .python-version) and the virtualenv.
COPY --from=ghcr.io/astral-sh/uv:0.13.0 /uv /uvx /usr/local/bin/

# just >= 1.58 is required for the `[windows] set shell` syntax in the justfile.
RUN curl --proto '=https' --tlsv1.2 -sSf https://just.systems/install.sh \
    | bash -s -- --tag 1.58.0 --to /usr/local/bin

# Rust toolchain for the native core (mujou._native) and uv-managed Pythons
# (3.14t for runs/fleet, 3.14 with GIL for tools/sweep).
USER vscode
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --no-modify-path --profile minimal --component rustfmt,clippy \
    && uv python install 3.14t 3.14
ENV PATH="/home/vscode/.cargo/bin:${PATH}"

# Claude Code (native installer, into ~/.local/bin).
RUN curl -fsSL https://claude.ai/install.sh | bash
ENV PATH="/home/vscode/.local/bin:${PATH}"
